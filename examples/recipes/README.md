Written for: developers who want to use tpt-ocr in a script or a program.

# Recipes

Short, working starting points. Each code recipe builds with the `std` feature, so run them
from the repository root with the models in `models/`.

| Recipe | What it shows | Run |
|---|---|---|
| Batch CLI | Many images at once, as text or JSON | see below |
| [`embed.rs`](embed.rs) | Building an engine in your own program; boxes and text | `cargo run --release --example embed --features std -- page.png models/crnn.tptm models/detector.tptm` |
| [`custom_recognizer.rs`](custom_recognizer.rs) | Wrapping the recogniser to keep only digits (meter readings, serial numbers) | `cargo run --release --example custom_recognizer --features std -- page.png models/crnn.tptm models/detector.tptm` |
| [`field_reader.rs`](field_reader.rs) | Keeping only lines in a fixed format (`AB-1234`), and listing what was rejected | `cargo run --release --example field_reader --features std -- page.png models/crnn.tptm models/detector.tptm` |

The models must match the charset in the code (printable ASCII), which is the default.

## Batch CLI

The CLI takes a directory, several files, or `-` for stdin.
The images in a directory are read in sorted order. A failing file is reported and the rest still run. The exit code is 1 if any file failed.

Text output, with the input name at the start of each line:

```sh
tpt-ocr scans/ --model models/crnn.tptm > all.txt
```

JSON output, one array with a `file` key on each object:

```sh
tpt-ocr scans/ --model models/crnn.tptm --json > all.json
```

Flag low-confidence lines for a person to check. They are marked `LOW` in text output, and
get `"low_confidence": true` in JSON. The exit code is not changed:

```sh
tpt-ocr scans/ --model models/crnn.tptm --threshold 0.8 --json > all.json
```

PowerShell, with one JSON file per input (create `out/` first, and put `tpt-ocr` on your PATH):

```powershell
Get-ChildItem scans -Filter *.png | ForEach-Object {
    tpt-ocr $_.FullName --model models/crnn.tptm --json | Out-File -Encoding utf8 "out/$($_.BaseName).json"
}
```

## Not covered yet

- **Training on your own font.** The synthetic generator draws with its own 5x7 glyph font,
  so there is no path yet to render text in a font you supply. Until there is, expect poor
  results on unfamiliar fonts. Send a sample with the "model accuracy on my document" issue
  template.
