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
[0.93] also beeO
[0.93] its great part
[1.00] 898
[1.00] go to
```

One character is wrong: `beeO` for `been`. The other three lines are exact. The
regression test scores the whole fixture at CER 0.0142 (see [TODO.md](../../TODO.md)).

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
