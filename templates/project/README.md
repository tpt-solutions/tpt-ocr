# {{project-name}}

A small program that reads text from an image with [tpt-ocr](https://github.com/tpt-solutions/tpt-ocr).

Download the recogniser and the detector (`crnn.tptm` and `detector.tptm`) from the tpt-ocr
release, check them with `SHA256SUMS`, and put them in a `models/` folder. Then:

```sh
cargo run --release -- page.png models/crnn.tptm models/detector.tptm
```

The output is one line per detected text line, with a confidence score.
