#!/usr/bin/env python3
"""Write the bundle's crops as raw tensors plus an input list for on-device runners.

Qualcomm's runners (`snpe-net-run`, `qnn-net-run`) and their quantizers
(`snpe-dlc-quantize --input_list`, `qnn-onnx-converter --input_list`) read one
headerless binary file per input, listed in a text file. This script writes
exactly that.

Usage (from the bundle root):
    python tools/make_raw_inputs.py --set reference   --out raw/reference
    python tools/make_raw_inputs.py --set calibration --out raw/calibration
    python tools/make_raw_inputs.py --set reference --out raw/ref_u8 --dtype uint8

Each file is one sample of shape [1, 480, 480, 3] (NHWC, RGB), C order:
  --dtype float32 (default): values u8/255 in [0, 1]. This is the model's real input.
  --dtype uint8: raw 0..255 pixels, for a pipeline that folds the /255 scaling
                 into the model or into the runtime's input quantization.
Writes <out>/<sample_id>.raw and <out>/input_list.txt (absolute paths, one per line,
in samples.json order). Pass the runner's outputs (one 2498-float32 file per
sample) to tools/validate.py --outputs <dir>.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="reference", choices=["reference", "calibration"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["float32", "uint8"], default="float32")
    args = ap.parse_args()

    samples = json.loads((BUNDLE / args.set / "samples.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    lines = []
    for s in samples:
        u8 = np.asarray(Image.open(BUNDLE / args.set / s["crop"]).convert("RGB"))[None]
        arr = u8 if args.dtype == "uint8" else (u8 / 255.0).astype(np.float32)
        path = (args.out / f"{s['id']}.raw").resolve()
        arr.tofile(path)
        lines.append(str(path))
    (args.out / "input_list.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} {args.dtype} tensors + input_list.txt to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
