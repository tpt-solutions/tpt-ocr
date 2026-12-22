// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The pipeline driver and its builder.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::error::OcrError;
use crate::image::OcrImage;
use crate::traits::{Detector, PostProcessor, Preprocessor, Recognizer};
use crate::types::{Document, TextRegion};

/// A configured OCR pipeline. Build one with [`OcrEngine::builder`].
pub struct OcrEngine {
    preprocessor: Box<dyn Preprocessor>,
    detector: Box<dyn Detector>,
    recognizer: Box<dyn Recognizer>,
    post_processor: Box<dyn PostProcessor>,
}

impl OcrEngine {
    /// Starts a builder with no components set.
    pub fn builder() -> OcrEngineBuilder {
        OcrEngineBuilder::default()
    }

    /// Runs only the preprocessor and detector, and returns the text regions in pixel
    /// coordinates of `image`. Use this to get boxes without recognition, or to pick
    /// regions to crop before running [`process`](Self::process).
    pub fn detect(&self, image: &OcrImage) -> Result<Vec<TextRegion>, OcrError> {
        let prepared = self.preprocessor.process(image)?;
        let binary = prepared.binary.view();
        self.detector.detect(&binary)
    }

    /// Runs the four stages on `image`.
    ///
    /// The detector sees the binarized image. The recognizer sees the grayscale
    /// image, which it was trained on. Both have the same geometry, so the
    /// detector's boxes apply to either.
    pub fn process(&self, image: &OcrImage) -> Result<Document, OcrError> {
        let prepared = self.preprocessor.process(image)?;
        let binary = prepared.binary.view();
        let regions = self.detector.detect(&binary)?;
        log::debug!("detected {} text regions", regions.len());
        let gray = prepared.gray.view();
        let lines = self.recognizer.recognize(&gray, &regions)?;
        log::debug!("recognised {} lines", lines.len());
        self.post_processor.process(lines)
    }
}

/// Builder for [`OcrEngine`]. Every stage must be set before [`build`](Self::build).
#[derive(Default)]
pub struct OcrEngineBuilder {
    preprocessor: Option<Box<dyn Preprocessor>>,
    detector: Option<Box<dyn Detector>>,
    recognizer: Option<Box<dyn Recognizer>>,
    post_processor: Option<Box<dyn PostProcessor>>,
}

impl OcrEngineBuilder {
    /// Sets the preprocessor (stage 1).
    pub fn with_preprocessor<P: Preprocessor + 'static>(mut self, p: P) -> Self {
        self.preprocessor = Some(Box::new(p));
        self
    }

    /// Sets the detector (stage 2).
    pub fn with_detector<D: Detector + 'static>(mut self, d: D) -> Self {
        self.detector = Some(Box::new(d));
        self
    }

    /// Sets the recognizer (stage 3).
    pub fn with_recognizer<R: Recognizer + 'static>(mut self, r: R) -> Self {
        self.recognizer = Some(Box::new(r));
        self
    }

    /// Sets the post-processor (stage 4).
    pub fn with_post_processor<P: PostProcessor + 'static>(mut self, p: P) -> Self {
        self.post_processor = Some(Box::new(p));
        self
    }

    /// Builds the engine. Fails with [`OcrError::Config`] if a stage is missing.
    pub fn build(self) -> Result<OcrEngine, OcrError> {
        Ok(OcrEngine {
            preprocessor: self.preprocessor.ok_or(OcrError::Config("preprocessor not set"))?,
            detector: self.detector.ok_or(OcrError::Config("detector not set"))?,
            recognizer: self.recognizer.ok_or(OcrError::Config("recognizer not set"))?,
            post_processor: self
                .post_processor
                .ok_or(OcrError::Config("post-processor not set"))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postprocess::DefaultPostprocessor;
    use crate::preprocess::DefaultPreprocessor;
    use alloc::vec::Vec;

    struct NoRecognizer;
    impl Recognizer for NoRecognizer {
        fn recognize(&self, _: &OcrImage, _: &[crate::types::TextRegion]) -> Result<Vec<crate::types::Line>, OcrError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn build_reports_missing_stage() {
        let err = OcrEngine::builder()
            .with_preprocessor(DefaultPreprocessor::new())
            .build()
            .err()
            .unwrap();
        assert_eq!(err, OcrError::Config("detector not set"));
    }

    #[test]
    fn detect_returns_no_regions_on_blank_page() {
        use crate::detect::ClassicalDetector;
        use alloc::vec;
        let data = vec![255u8; 16 * 16];
        let img = OcrImage::new(&data, 16, 16, 16, 1).unwrap();
        let engine = OcrEngine::builder()
            .with_preprocessor(DefaultPreprocessor::new())
            .with_detector(ClassicalDetector::default())
            .with_recognizer(NoRecognizer)
            .with_post_processor(DefaultPostprocessor::new())
            .build()
            .unwrap();
        assert!(engine.detect(&img).unwrap().is_empty());
    }

    #[test]
    fn blank_page_gives_empty_document() {
        use crate::detect::ClassicalDetector;
        use alloc::vec;
        let data = vec![255u8; 16 * 16];
        let img = OcrImage::new(&data, 16, 16, 16, 1).unwrap();
        let engine = OcrEngine::builder()
            .with_preprocessor(DefaultPreprocessor::new())
            .with_detector(ClassicalDetector::default())
            .with_recognizer(NoRecognizer)
            .with_post_processor(DefaultPostprocessor::new())
            .build()
            .unwrap();
        assert!(engine.process(&img).unwrap().is_empty());
    }

    /// Fails unless the recognizer receives the grayscale image (value 100 stays 100).
    struct ExpectGray;
    impl Recognizer for ExpectGray {
        fn recognize(&self, image: &OcrImage, _: &[crate::types::TextRegion]) -> Result<Vec<crate::types::Line>, OcrError> {
            match image.pixel(10, 10) {
                Some(&[100]) => Ok(Vec::new()),
                _ => Err(OcrError::Backend("recogniser did not get grayscale input")),
            }
        }
    }

    #[test]
    fn recognizer_gets_grayscale_detector_gets_binary() {
        use crate::detect::ClassicalDetector;
        use alloc::vec;
        let data = vec![100u8; 64 * 64];
        let img = OcrImage::new(&data, 64, 64, 64, 1).unwrap();
        let engine = OcrEngine::builder()
            .with_preprocessor(DefaultPreprocessor::new())
            .with_detector(ClassicalDetector::default())
            .with_recognizer(ExpectGray)
            .with_post_processor(DefaultPostprocessor::new())
            .build()
            .unwrap();
        assert!(engine.process(&img).is_ok());
    }
}
