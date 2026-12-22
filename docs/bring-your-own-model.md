Written for: developers with their own recogniser or detector model, or with a document the bundled model reads badly.

# Bring your own model

tpt-ocr loads models in its own `TPTM` format and runs them with `NativeBackend`. You can use
a different alphabet, or a model you trained yourself, as long as it fits the layers below.
Read [architecture.md](architecture.md) first for the four stages.

## 1. Check that the model fits

**Recogniser (CRNN, CTC).** The input is one grayscale line, shape `[1, 1, 32, W]`, with values
in `[0, 1]` (paper is white). The output is `[T, C]` logits, where class 0 is the CTC blank.
The network may use only these layers: 2-D convolution, ReLU, max-pooling, mean over height,
a height-to-sequence transpose, and a linear layer per time step. Any other layer will not load.

**Detector (optional).** The neural detector expects a binarised image with ink below 128, and
a per-pixel text probability map out. It must match the segmentation network in
`tools/detector/detector.py`. For a different detector architecture, implement the
`Detector` trait in Rust instead.

You do not need a neural detector. `--detector classical` works on any text on a light
background, but it is less accurate on the page metric (see [TODO.md](../TODO.md)).

## 2. Use your own alphabet

The alphabet is the charset, and it must match the model's classes exactly, in the same order.
Class `k` is `charset[k - 1]`.

```sh
tpt-ocr meter.png --model my.tptm --charset "0123456789." --detector classical
```

The default charset is printable ASCII (`0x20`–`0x7E`). The space character is special:
`SPACE_BIAS` in `src/recognize/mod.rs` boosts its class before decoding. If your alphabet has
no space, the bias does nothing. Include a space only if your model learned one.

## 3. Train a recogniser

The training script `tools/crnn/train.py` has the default charset built in. To train on a
different alphabet:

1. Set `CHARSET` in `tools/crnn/train.py` to your characters, in the order you want the
   classes, and update `CLASSES` (it is `len(CHARSET) + 1`). Keep the same order in your
   `--charset` argument.
2. Generate labelled line images with the same file layout as `examples/gen_dataset`: an
   `images/` folder and a `labels.tsv` with one `file<TAB>text` row per image.
3. Train, then export:

   ```sh
   python tools/crnn/train.py --data my_lines --val my_lines_val --out models/my.tptm --epochs 6
   ```

The script saves `models/my.tptm.pt` (the checkpoint) and `models/my.tptm` after each epoch.
To make an INT8 file, run `python tools/export.py crnn models/my.tptm.pt models/my_int8.tptm --int8`.

Check the result with a held-out set before you trust it:

```sh
cargo run --release --example eval_lines --features std -- my_lines_val models/my.tptm 2000
```

## 4. Know the limits

- **Synthetic training only.** The bundled models are trained on our own synthetic text. Real
  scans, photographs and unusual fonts are not measured. Test on your own documents.
- **No font rendering yet.** The synthetic generator draws with its built-in 5×7 font. You
  cannot yet train on your own font by pointing the generator at a font file. Use real
  labelled line images instead, or open an issue with a sample.
- **Fixed input height.** The recogniser expects 32 pixels. Change `--height` only if you
  also trained at that height.
- **Greedy decoding only.** There is no beam search or lexicon, so a noisy line gives a noisy
  result.

## 5. Report a problem

If the bundled model reads your document badly, open the "Accuracy: model accuracy on my
document" issue. It asks for a sample and the expected output.
