# SpeciesNet classifier (fine-tuned): bundle for the AX Visio port

This folder holds everything needed to convert the fine-tuned SpeciesNet species
classifier for the AX Visio (Qualcomm QCS605: Kryo 300 CPU, Adreno 615 GPU,
Hexagon 685 DSP) and to check that the converted model still gives the same answers.

It comes from Simon Hedrich's master's thesis (inovex) on wildlife detection on
embedded hardware. Questions about the model go to him.

## TL;DR

1. Convert `model/model.onnx` (or `model/model.torchscript`) with your toolchain.
   The input is **NHWC float32 `[1, 480, 480, 3]`, RGB, scaled to 0–1**. The output is
   **2,498 logits**.
2. Quantizing to int8? Calibrate with `calibration/` (225 crops, one per class, from the training data).
3. Run the converted model on the 450 crops in `reference/`
   (`tools/make_raw_inputs.py` writes them as raw tensors plus `input_list.txt`).
4. `python tools/validate.py --outputs <outputs> --tier fp32|fp16|int8`. It compares
   against the fp32 reference logits and the ground truth, and prints PASS/FAIL.

## What the model is

| | |
|---|---|
| Base model | Google SpeciesNet v4.0.3a classifier ("always_crop"), EfficientNetV2-M |
| Fine-tuning | Last 25 % of the parameter tensors (28.2 M of 52.7 M parameters, incl. the head) trained on 225 mammal classes (real images, MegaDetector crops). The 2,498-class head was kept |
| Parameters / compute | 52.7 M params, 49.2 GFLOPs per inference at 480×480 |
| File size | ~224 MB fp32 |
| Role in the pipeline | Second stage. MegaDetector (or another animal detector) finds boxes, and this model classifies each box crop |
| Graph origin | SpeciesNet was trained in TensorFlow; the PyTorch release is an `onnx2torch` conversion of that graph. This is why the input is NHWC: the graph transposes it to NCHW right at the start (and the `Pad` ops are TensorFlow-style "SAME" padding). `model/onnx_ops.txt` lists all operators |
| License | SpeciesNet code and weights: Apache-2.0 |

## Folder layout

```
model/
  model.onnx            ONNX, opset 17, batch 1. input "images" [1,480,480,3], output "output0"
                        (its batch dim is declared symbolic; fix it to 1 if the converter asks)
  model.slim.onnx       same graph after onnxslim (fewer nodes, identical outputs). Try it if the converter chokes
  model.torchscript     frozen TorchScript (e.g. for Qualcomm AI Hub, which accepts TorchScript)
  labels.txt            2,498 classes in output order: uuid;class;order;family;genus;species;common name
  leaf_to_225.npy/.csv  maps each of the 2,498 outputs to one of the 225 project classes (-1 = none)
  classes_225.csv       the 225 project classes (row index = idx_225)
  onnx_ops.txt          operator inventory, input/output shapes
  manifest.json         export metadata (hashes, torch version)
  gate.json             export check: ONNX vs PyTorch, max |Δlogit| 6.5e-5
reference/              VALIDATION SET: 450 crops, 2 per class, real test split
  images/               the original full images (as downloaded)
  crops/                the exact model input for each sample: 480×480 uint8 RGB PNG
  samples.json          per sample: id, files, bbox, ground truth, reference top-5
  reference_logits.npy  [450, 2498] float32, fp32 TorchScript on x86 CPU
calibration/            QUANTIZATION SET: 225 crops, 1 per class: 175 real train crops + 50 synthetic train
                        crops for the classes that have no real training images (no overlap with reference/)
  crops/, samples.json
tools/
  preprocess.py         standalone preprocessing (numpy + Pillow), the spec to port to the device
  run_reference.py      runs model.onnx / model.torchscript on the crops on the host
  make_raw_inputs.py    writes .raw tensors + input_list.txt for snpe-net-run / qnn-net-run / quantizers
  validate.py           scores your outputs against the reference (numpy only)
build_report.json       how the bundle was built and the parity checks
```

## Input / output contract

**Input:** `float32 [1, 480, 480, 3]`, NHWC, RGB, values = `uint8_pixel / 255`.
There is no mean/std normalization.

**Output:** `float32 [1, 2498]` logits. Apply softmax yourself. Class `i` is line `i` of
`labels.txt`. The common name is the last `;`-separated field.

Optional 225-class view (how the thesis scores it): softmax, then add each leaf's
probability to class `leaf_to_225[i]` (skip `-1`). Argmax over the 225 sums gives the
predicted project class. `validate.py` has a 10-line implementation (`project_225`).

## Preprocessing (must match exactly)

`tools/preprocess.py` is the reference. It reproduces SpeciesNet's own
`preprocess()`; see `build_report.json → preprocess_parity_standalone_vs_speciesnet`
for how closely. On the 675 bundle crops it is never more than ±1 off, and only
0.0004 % of values differ (1,716 of 466 M); 73 crops are bit-exact.

1. Decode the image to RGB uint8. **No EXIF rotation.**
2. Bbox in normalized `[xmin, ymin, width, height]`. Pixel crop =
   `top = int(ymin·H)`, `left = int(xmin·W)`, `h = int(height·H)`, `w = int(width·W)` (truncate).
3. Resize the crop to **480×480 without keeping the aspect ratio** (stretch).
   Bilinear, half-pixel centres (`align_corners=False`), **no antialiasing**. Done on
   float32 values in [0, 1].
4. Round back to uint8 by truncation: `u8 = (int)(x · 255.999)`.
5. Model input = `u8 / 255` as float32.

The uint8 round-trip in step 4 is part of the spec. The model was trained on inputs
that passed through it.

## How to validate a conversion

**0. Host sanity check (2 minutes, recommended).** Checks that your Python setup
reads the bundle correctly:

```bash
pip install numpy pillow onnxruntime
python tools/run_reference.py --model model/model.onnx --out host_onnx.npy
python tools/validate.py --outputs host_onnx.npy --tier fp32     # must PASS
```

**1. Convert.** Use whichever toolchain (SNPE/QNN converters, Qualcomm AI Hub, …).
Things to watch:
- NHWC input with an in-graph transpose. Keep it, or cut the first `Transpose`
  and feed NCHW, whichever suits the runtime.
- For int8 calibration: `python tools/make_raw_inputs.py --set calibration --out raw/calibration`
  and pass `raw/calibration/input_list.txt` to the quantizer. If your quantized model
  takes uint8 input, use `--dtype uint8` and make sure the `/255` scaling happens
  somewhere (in the input encoding or the first layer).

**2. Run the reference set on the device.**

```bash
python tools/make_raw_inputs.py --set reference --out raw/reference
# e.g. snpe-net-run --container model.dlc --input_list raw/reference/input_list.txt --output_dir out_dsp
```

**3. Validate.**

```bash
python tools/validate.py --outputs out_dsp/ --tier int8
```

`validate.py` reads `Result_<i>/*.raw` (SNPE/QNN layout), a folder of
`<sample_id>.raw|.npy`, or one `[450, 2498]` `.npy`. Logits or probabilities both work
(auto-detected). It prints:

- top-1 agreement with the fp32 reference (2,498 classes, and after projection to 225)
- whether the reference top-1 is in the candidate's top-5
- softmax and logit error, cosine similarity
- 225-class accuracy against the ground truth, reference vs. converted

It writes `validation_report.json` with every disagreeing sample.

Suggested thresholds (rules of thumb for a conversion check, not thesis results):

| tier | top-1 agreement (2,498 / 225) | max prob error | max accuracy drop |
|---|---|---|---|
| fp32 | ≥ 99.5 % / 99.5 % | ≤ 0.01 | 0.5 pp |
| fp16 | ≥ 98 % / 98 % | ≤ 0.05 | 1 pp |
| int8 | ≥ 85 % / 90 % | – | 3 pp |

**4. Validate the on-device preprocessing (separately).** The crops above skip
preprocessing on purpose, so model and preprocessing errors don't mix. To test the
device's own crop/resize, feed it `reference/images/<id>.*` with the sample's
`bbox_norm_xywh` from `samples.json`. Compare the resulting 480×480 crop with
`reference/crops/<id>.png` (expect at most ±1 per pixel; JPEG decoders can differ
slightly), or simply run `validate.py` on the end-to-end outputs.

## Expected numbers

- Reference fp32 on this 450-crop set: **225-class top-1 accuracy 63.6 %** (286/450).
  The ceiling is 95.1 %, because 22 samples belong to the unreachable classes below.
- On the full real test split (92,094 crops) the fine-tuned classifier reaches
  70.6 % top-1 and 62.2 % macro-F1 (225 classes). The 450-crop set is balanced per
  class, so its accuracy differs from the full-set figure. Compare converted vs.
  reference on this set, not against 70.6 %.
- Host parity of the exports on these 450 crops: ONNX Runtime max |Δlogit| 1.3e-4 vs. the
  TorchScript reference, and the native PyTorch training model is bit-identical to it.
  Top-1 agreement is 100 % for both.

## Caveats

- **11 of the 225 classes can never be predicted.** SpeciesNet's taxonomy has no leaf
  for them: blackbuck, eared seals, elephant seal, japanese macaque, kob, pinniped clade,
  ring-tailed lemur, saiga, sea otter, walrus, yak. Their 22 reference samples are
  always "wrong", for the reference and the converted model alike. That is expected
  and does not count against the conversion (agreement metrics are unaffected).
- Images with an EXIF rotation tag were left out of the sets, so decoders that do or
  don't rotate behave the same here. On the device, the camera frames have no such
  ambiguity.
- **Images are for internal validation only.** They come from iNaturalist, GBIF,
  Wikimedia Commons and Open Images under various licenses (mostly CC). Do not
  redistribute them outside inovex.

## Provenance

Fine-tuned checkpoint `teacher-finetune-ff0.75-bs64-20260909-231034/best.pt`
(sha256 in `build_report.json`). Exported with `scripts/benchmark/1-export_models.py`.
This bundle was built by `scripts/benchmark/7-build_speciesnet_handoff.py` in the thesis
repository; the tools live in `scripts/benchmark/speciesnet_handoff/`.
