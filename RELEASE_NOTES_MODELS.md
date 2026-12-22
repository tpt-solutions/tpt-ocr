Written for: people who download tpt-ocr models to run the OCR CLI or library.

# tpt-ocr models, release 2026-12-23 (draft)

Three trained models for the tpt-ocr engine: a text-line recogniser in full precision, the same recogniser quantised to INT8, and a text-box detector. All three were trained by TPT Solutions on our own synthetic data. No third-party data or pretrained weights were used.

## Files

| File | Size | SHA-256 | Format | What it is |
|---|---|---|---|---|
| `crnn.tptm` | 348,276 bytes | `924b171f538d06518a8de8943e1a383edca3b33c1d4dfb56de0e450846718364` | TPTM v1 | Text-line recogniser, f32 weights. Use this one for the highest accuracy. |
| `crnn_int8.tptm` | 88,290 bytes | `cd2bd8985bc39f244d127039d4c24bd485e1c800b7fd69f0a9e160740729598c` | TPTM v2 | The same recogniser with INT8 weight storage. About 4x smaller. Accuracy is the same on our test sets. Compute is still f32. |
| `detector.tptm` | 185,856 bytes | `1aa30344c961debd1855c6e0f3e1a9bec08dc9fc776e02cdd230317bd22e4c5b` | TPTM v1 | Text-box detector. The CLI uses it by default. |

Verify a download before you use it:

```sh
sha256sum -c SHA256SUMS
```

Use the `SHA256SUMS` file attached to this release. It lists the three hashes above.

## Results

Measured with the repository's evaluation examples on our own synthetic test sets. These are not measurements on real scans. See Limitations.

| Model | Test set | Result |
|---|---|---|
| `crnn.tptm` | 500 synthetic text lines | Character error rate 0.0024, exact-line match 0.9820. Speed 5.4 to 5.8 ms per line on the development machine (desktop CPU, release build). |
| `crnn_int8.tptm` | Same as above, as used by the test fixture | Same accuracy as `crnn.tptm` on our test sets. |
| `detector.tptm` | 500 synthetic pages | Box precision 0.854, recall 0.822, F1 0.838. About 244 ms per page at 320x320 on the development machine. |
| All, end to end | 40-page regression fixture (about 1,200 characters) | Neural detector: character error rate 0.0161. Classical detector: 0.0254. |

## Changes since the previous models

- The recogniser was fine-tuned for three more epochs on 100,000 new synthetic lines, at a lower learning rate. Validation character error rate went from 0.0031 to 0.0024. Exact-line match went from 0.9785 to 0.9820.
- The INT8 file was re-exported from the fine-tuned recogniser.
- The detector is unchanged from the previous release.

## Licence

- The model weights are licensed under MIT OR Apache-2.0, the same as the code.
- Training used only our own synthetic data. The glyphs, word list and generator are our own. MJSynth and SynthText were checked and excluded (see [DATA_LICENSES.md](DATA_LICENSES.md)).
- Training used PyTorch (BSD-3-Clause), which does not restrict the weights.

## Limitations

- **English, Latin alphabet only.** Other languages and scripts are not supported.
- **Trained only on synthetic text.** Accuracy on scanned documents, photographs, handwriting and unusual fonts is not measured. In our early tests, a page rendered with a different font gave poor output. Check the model on your own documents before you rely on it.
- **Random-looking strings are the weakest case.** Most remaining errors in our fixture are on lines of random tokens, such as `M9` or `X?bR`, and on stray noise. Dictionary words are almost always exact.
- **The recogniser expects grey, not binarised, input.** The engine handles this. Pass it the grey image if you call the recogniser directly.
- **No spaces in the scoring.** The character error rate above removes whitespace, because the detector does not yet restore spaces between words.

## Using these files

```sh
tpt-ocr scan.png --model models/crnn.tptm
# uses models/detector.tptm from the same directory by default
```

Use `crnn_int8.tptm` in place of `crnn.tptm` if disk space or memory matters more than the last fraction of accuracy.

## Release

- Tag: `models-TBD` (to be chosen when published)
- Assets: the three `.tptm` files and `SHA256SUMS`
