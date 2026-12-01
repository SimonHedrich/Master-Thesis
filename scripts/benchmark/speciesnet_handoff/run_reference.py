#!/usr/bin/env python3
"""Run the exported model on the bundle's crops and save the logits.

This is how `reference/reference_logits.npy` was produced (with TorchScript on
an x86 CPU in fp32). Use it to check that your host toolchain reproduces the
reference before you convert anything, or to run a converted ONNX model on the host.

Usage (from the bundle root):
    pip install numpy pillow onnxruntime          # or torch, for --backend torchscript
    python tools/run_reference.py --model model/model.onnx --out my_logits.npy
    python tools/run_reference.py --model model/model.torchscript --backend torchscript --out ts.npy
    python tools/run_reference.py --set calibration --model model/model.onnx --out calib.npy

Output: float32 array [N, 2498], one row per sample, in the order of the set's
samples.json. Pass it to tools/validate.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]


def load_inputs(set_name: str) -> tuple[list[dict], np.ndarray]:
    samples = json.loads((BUNDLE / set_name / "samples.json").read_text())
    crops = np.stack(
        [np.asarray(Image.open(BUNDLE / set_name / s["crop"]).convert("RGB")) for s in samples]
    )
    return samples, (crops / 255.0).astype(np.float32)  # [N, 480, 480, 3]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--backend", choices=["onnx", "torchscript"], default="onnx")
    ap.add_argument("--set", default="reference", choices=["reference", "calibration"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    samples, x = load_inputs(args.set)
    print(f"{len(samples)} samples from {args.set}/, input {x.shape[1:]} NHWC float32")
    out = np.zeros((len(x), 2498), dtype=np.float32)

    if args.backend == "onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        for i in range(len(x)):
            out[i] = sess.run(None, {name: x[i : i + 1]})[0][0]
    else:
        import torch

        m = torch.jit.load(str(args.model), map_location="cpu").eval()
        with torch.no_grad():
            for i in range(len(x)):
                out[i] = m(torch.from_numpy(x[i : i + 1])).numpy()[0]

    np.save(args.out, out)
    print(f"wrote {args.out}  {out.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
