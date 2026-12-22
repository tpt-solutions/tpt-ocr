Written for: people who download tpt-ocr models to run the OCR CLI or library.

# tpt-ocr models, release 2026-12-23

Three trained models for the tpt-ocr engine: a text-line recogniser in full precision, the same recogniser quantised to INT8, and a text-box detector. All three were trained by TPT Solutions on our own synthetic data. No third-party data or pretrained weights were used.

## Files

| File | Size | SHA-256 | Format | What it is |
|---|---|---|---|---|
| `crnn.tptm` | 348,276 bytes | `73149bf0e334d45c10a00dc1109d249a96f6bfab8afcb747a8158c465e760f14` | TPTM v1 | Text-line recogniser, f32 weights. Use this one for the highest accuracy. |
| `crnn_int8.tptm` | 88,290 bytes | `9ccde95bc221a96b21c3a51750bd6bdfea084efa368d0a8de80480ef5d951078` | TPTM v2 | The same recogniser with INT8 weight storage. About 4x smaller. Accuracy is the same on our test sets. Compute is still f32. |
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
| `crnn.tptm` | 2,000 synthetic text lines (held-out seed) | Character error rate 0.0018, exact-line match 0.9845. Speed about 6 ms per line on the development machine (desktop CPU, release build). |
| `crnn.tptm` | 1,000 synthetic lines with random tokens | Character error rate 0.0104, exact-line match 0.9110. Previous release: 0.0176 and 0.8890. |
| `crnn_int8.tptm` | Same as above, as used by the test fixture | Same accuracy as `crnn.tptm` on our test sets. |
| `detector.tptm` | 500 synthetic pages | Box precision 0.854, recall 0.822, F1 0.838. About 244 ms per page at 320x320 on the development machine. |
| All, end to end | 40-page regression fixture (about 1,200 characters) | Neural detector: character error rate 0.0192, or 0.0233 with spaces counted. Classical detector: 0.0231, or 0.0329 with spaces. The previous release scored 0.0161 and 0.0254 without spaces, and 0.0199 with spaces for the neural detector. |

## Changes since the previous models

- The recogniser was fine-tuned for two more epochs, at a lower learning rate, on a mix of 30,000 normal synthetic lines and 60,000 lines with many random tokens (about half of each line). The aim was the random-token weakness noted in earlier releases.
- Standard synthetic validation: character error rate 0.0024 to 0.0018, exact-line match 0.9820 to 0.9850.
- Random-token synthetic lines: character error rate 0.0176 to 0.0102.
- Trade-off: on the 40-page fixture the neural-detector result got slightly worse without spaces (0.0161 to 0.0192, about four characters). The classical result improved (0.0254 to 0.0231).
- Spacing fix: the recogniser had started to drop spaces between words. A decoder bias on the space class (`SPACE_BIAS` = 2.0) recovers most of them. It is code, not a model change, so the model files are the same as in the mixed-data draft. The bias slightly lowers exact-line match on the f32 model (0.9850 to 0.9845 synthetic, 0.9130 to 0.9110 random-token). The fixture's spaced error drops from 0.0288 to 0.0233 (neural).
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
- **Spaces can still be missed.** The space bias fixes most missing spaces on our fixture, but not all. The character error rate above removes whitespace and does not show missed spaces; the release's regression numbers with spaces are listed in the results table.
- **No spaces in the scoring.** The character error rate above removes whitespace, because the detector does not yet restore spaces between words.

## Using these files

Download and check the files with the CLI (needs `curl` on the PATH):

```sh
tpt-ocr fetch-model crnn --dir models
tpt-ocr fetch-model detector --dir models
```

Or run the CLI on files you already have:

```sh
tpt-ocr scan.png --model models/crnn.tptm
# uses models/detector.tptm from the same directory by default
```

Use `crnn_int8.tptm` in place of `crnn.tptm` if disk space or memory matters more than the last fraction of accuracy.

## Release

- Tag: `models-2026-12-23` (on commit `e3f35f8`, which is on `origin/master`)
- Assets: the three `.tptm` files and `SHA256SUMS`
