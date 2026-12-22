# Quick start

Run the OCR CLI on a sample page, using the models committed in `tests/fixtures/models`.
This takes three commands from a clone of the repository.

```sh
cargo build --release --features std
target/release/tpt-ocr examples/quickstart/page.png --model tests/fixtures/models/crnn_int8.tptm
```

The neural detector is the default. The CLI loads `detector.tptm` from the same directory
as the `--model` file, which is `tests/fixtures/models/detector.tptm` here.

## What you should see

`page.png` is a synthetic grey page with four lines of text. The ground truth is:

```
also been
its great part
898
go to
```

[`expected.txt`](expected.txt) is what this version of the CLI prints:

```
[0.95] also been
[0.97] its greatpart
[1.00] 898
[1.00] go to
```

Three lines match the ground truth. The space in `its great part` is missing: the recogniser
merged the two words. The earlier model got this line right, and the change is a known
trade-off of the mixed-data model (see [TODO.md](../../TODO.md)). The regression test scores
the 40-page fixture at neural CER 0.0192 and classical CER 0.0231. The regression test removes
whitespace before scoring, so it does not catch missing spaces. Other pages still have errors,
so check your own documents.

## Other options

```sh
# JSON with pixel boxes, in reading order
target/release/tpt-ocr examples/quickstart/page.png --model tests/fixtures/models/crnn_int8.tptm --json

# Classical detector instead of the neural one
target/release/tpt-ocr examples/quickstart/page.png --model tests/fixtures/models/crnn_int8.tptm --detector classical

# Several inputs: a directory, or stdin with -
target/release/tpt-ocr examples/quickstart/ --model tests/fixtures/models/crnn_int8.tptm
target/release/tpt-ocr - --model tests/fixtures/models/crnn_int8.tptm < examples/quickstart/page.png
```

Run `target/release/tpt-ocr --help` for every option.
