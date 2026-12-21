# Clean-room log

tpt-ocr is implemented from published papers and mathematical descriptions only.
Before writing a module, its implementer records the sources below. Existing OCR
source code (Tesseract, PaddleOCR, OpenCV text modules, and similar) must not be
read. If anyone does read such code, record it here and do not use that module
until it has been rewritten by someone who has not read it.

## Modules

| Module | Source(s) | Implemented by | Date | Notes |
|---|---|---|---|---|
| `preprocess::grayscale` | ITU-R BT.601 luma weights (public standard) | TPT Solutions | 2026-12-22 | Integer weights 77/150/29 over 256. |
| `preprocess::sauvola` | Sauvola & Pietikäinen, "Adaptive document image binarization", Pattern Recognition 33(2), 2000 | TPT Solutions | 2026-12-22 | Integral-image window statistics. |
| `preprocess::deskew` | Baird, "The skew angle of printed documents", 1987 | TPT Solutions | 2026-12-22 | Projection-profile peak score. |
| `detect::contour` | Suzuki & Abe, "Topological structural analysis of digitized binary images by border following", CVGIP 30(1), 1985 | TPT Solutions | 2026-12-22 | Flat border list. No hierarchy output. |
| `detect` (RDP) | Ramer 1972; Douglas & Peucker 1973 | TPT Solutions | 2026-12-22 | Polyline simplification. |
| `layout` | Nagy & Seth, "Hierarchical representation of optically scanned documents", ICPR 1984 | TPT Solutions | 2026-12-22 | Cut chosen by widest valid gap. Ties go to horizontal. |
| `ctc` | Graves et al., "Connectionist Temporal Classification", ICML 2006 | TPT Solutions | 2026-12-22 | Greedy decoding only. |
| `recognize` | Shi, Bai & Yao, "An End-to-End Trainable Neural Network for Image-based Sequence Recognition" (CRNN), TPAMI 2017 | TPT Solutions | 2026-12-22 | Generic over `TensorBackend`. No weights. |

## Attestation

- [ ] Each implementer confirms that they did not read existing OCR source code while writing the modules above.

Implementer name and date: ______________________
