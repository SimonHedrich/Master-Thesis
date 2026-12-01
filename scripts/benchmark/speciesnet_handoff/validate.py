#!/usr/bin/env python3
"""Compare a converted model's outputs with the fp32 reference and the ground truth.

Needs numpy only.

Usage (from the bundle root):
    python tools/validate.py --outputs my_logits.npy                 # [N, 2498] array
    python tools/validate.py --outputs output_dir/ --tier int8       # per-sample files
    python tools/validate.py --outputs reference/reference_logits.npy  # self-check, must pass

--outputs takes one of:
  * a .npy file of shape [N, 2498], rows in reference/samples.json order;
  * a directory of per-sample outputs, either
      <sample_id>.raw / <sample_id>.npy   (2498 values each), or
      Result_<i>/<anything>.raw           (snpe-net-run / qnn-net-run layout,
                                           i = line in input_list.txt).
Raw files are read as float32 (use --raw-dtype to change).

Outputs may be logits or softmax probabilities; this is auto-detected (override with
--kind). Logit differences are only reported when both sides are logits.

What it reports:
  agreement     share of samples where the candidate's top-1 equals the reference's top-1,
                over the 2,498 SpeciesNet classes (leaf) and after projection to the 225
                project classes (proj225)
  top-5 recall  share where the reference's top-1 is within the candidate's top-5
  prob error    max / mean absolute difference of the softmax probabilities
  cosine        mean cosine similarity of the logit (or probability) vectors
  accuracy      225-class top-1 accuracy against the ground truth, reference vs. candidate

--tier picks suggested pass thresholds (fp32, fp16, int8). They are rules of thumb
for a conversion check, not thesis results. The exit code is 0 on pass and 1 on fail.
A JSON report and the list of disagreeing samples are written next to the outputs
(or to --report).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

BUNDLE = Path(__file__).resolve().parents[1]
NUM_LEAF = 2498

# Suggested acceptance thresholds per numeric regime.
TIERS = {
    "fp32": {"agree_leaf": 0.995, "agree_225": 0.995, "max_prob_err": 0.01, "acc_drop_pp": 0.5},
    "fp16": {"agree_leaf": 0.98, "agree_225": 0.98, "max_prob_err": 0.05, "acc_drop_pp": 1.0},
    "int8": {"agree_leaf": 0.85, "agree_225": 0.90, "max_prob_err": None, "acc_drop_pp": 3.0},
}


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def project_225(probs: np.ndarray, leaf_to_225: np.ndarray) -> np.ndarray:
    """Sum each leaf's probability into its project class (same rule as the thesis eval)."""
    out = np.zeros((probs.shape[0], 225), dtype=np.float64)
    mapped = leaf_to_225 >= 0
    np.add.at(out.T, leaf_to_225[mapped], probs[:, mapped].T)
    return out


def top1_225(p225: np.ndarray) -> np.ndarray:
    pred = p225.argmax(axis=1)
    pred[p225.sum(axis=1) <= 0] = -1  # all mass outside the 225 classes
    return pred


def _read_file(path: Path, raw_dtype: str) -> np.ndarray:
    arr = np.load(path) if path.suffix == ".npy" else np.fromfile(path, dtype=raw_dtype)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.size != NUM_LEAF:
        raise ValueError(f"{path}: expected {NUM_LEAF} values, got {arr.size}")
    return arr


def load_outputs(path: Path, samples: list[dict], raw_dtype: str) -> np.ndarray:
    if path.is_file():
        arr = np.load(path).astype(np.float32)
        arr = arr.reshape(arr.shape[0], -1)
        if arr.shape != (len(samples), NUM_LEAF):
            raise ValueError(f"{path}: expected shape {(len(samples), NUM_LEAF)}, got {arr.shape}")
        return arr

    rows = []
    result_dirs = {int(m.group(1)): d for d in path.iterdir() if (m := re.fullmatch(r"Result_(\d+)", d.name))}
    for i, s in enumerate(samples):
        if result_dirs:
            files = sorted(result_dirs[i].rglob("*.raw")) if i in result_dirs else []
            if len(files) != 1:
                raise FileNotFoundError(f"Result_{i}/ must hold exactly one .raw output, found {len(files)}")
            rows.append(_read_file(files[0], raw_dtype))
        else:
            cands = [path / f"{s['id']}.npy", path / f"{s['id']}.raw"]
            hit = next((c for c in cands if c.exists()), None)
            if hit is None:
                raise FileNotFoundError(f"no output for sample {s['id']} in {path}")
            rows.append(_read_file(hit, raw_dtype))
    return np.stack(rows)


def looks_like_probs(arr: np.ndarray) -> bool:
    return bool(arr.min() >= 0 and np.allclose(arr.sum(axis=1), 1.0, atol=1e-2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--tier", choices=list(TIERS), default="fp32")
    ap.add_argument("--kind", choices=["auto", "logits", "probs"], default="auto")
    ap.add_argument("--raw-dtype", default="float32", help="dtype of .raw output files")
    ap.add_argument("--report", type=Path, help="where to write the JSON report")
    args = ap.parse_args()

    samples = json.loads((BUNDLE / "reference" / "samples.json").read_text())
    ref_logits = np.load(BUNDLE / "reference" / "reference_logits.npy").astype(np.float64)
    leaf_to_225 = np.load(BUNDLE / "model" / "leaf_to_225.npy")
    labels = (BUNDLE / "model" / "labels.txt").read_text().splitlines()
    gt = np.array([s["gt_idx_225"] for s in samples])

    cand = load_outputs(args.outputs, samples, args.raw_dtype).astype(np.float64)
    if not np.isfinite(cand).all():
        print("FAIL: candidate outputs contain NaN/Inf")
        return 1
    kind = args.kind if args.kind != "auto" else ("probs" if looks_like_probs(cand) else "logits")
    cand_p = cand if kind == "probs" else softmax(cand)
    ref_p = softmax(ref_logits)

    ref_top1 = ref_logits.argmax(axis=1)
    cand_top1 = cand_p.argmax(axis=1)
    cand_top5 = np.argsort(-cand_p, axis=1)[:, :5]
    ref_225, cand_225 = top1_225(project_225(ref_p, leaf_to_225)), top1_225(project_225(cand_p, leaf_to_225))

    vec_r, vec_c = (ref_logits, cand) if kind == "logits" else (ref_p, cand_p)
    cos = (vec_r * vec_c).sum(1) / (np.linalg.norm(vec_r, axis=1) * np.linalg.norm(vec_c, axis=1))
    prob_err = np.abs(cand_p - ref_p)

    m = {
        "n": len(samples),
        "output_kind": kind,
        "agree_leaf": float((cand_top1 == ref_top1).mean()),
        "agree_225": float((cand_225 == ref_225).mean()),
        "top5_recall_of_ref_top1": float((cand_top5 == ref_top1[:, None]).any(1).mean()),
        "max_prob_err": float(prob_err.max()),
        "mean_prob_err": float(prob_err.mean()),
        "mean_cosine": float(cos.mean()),
        "min_cosine": float(cos.min()),
        "acc_225_reference": float((ref_225 == gt).mean()),
        "acc_225_candidate": float((cand_225 == gt).mean()),
    }
    if kind == "logits":
        d = np.abs(cand - ref_logits)
        m["max_abs_logit_err"], m["mean_abs_logit_err"] = float(d.max()), float(d.mean())
    m["acc_drop_pp"] = 100 * (m["acc_225_reference"] - m["acc_225_candidate"])

    thr = TIERS[args.tier]
    checks = {
        "agree_leaf": m["agree_leaf"] >= thr["agree_leaf"],
        "agree_225": m["agree_225"] >= thr["agree_225"],
        "acc_drop_pp": m["acc_drop_pp"] <= thr["acc_drop_pp"],
    }
    if thr["max_prob_err"] is not None:
        checks["max_prob_err"] = m["max_prob_err"] <= thr["max_prob_err"]
    passed = all(checks.values())

    print(f"samples: {m['n']}   outputs: {kind}   tier: {args.tier}")
    print(f"  top-1 agreement, 2498 leaf classes : {m['agree_leaf']:.2%}  (>= {thr['agree_leaf']:.1%})")
    print(f"  top-1 agreement, 225 project classes: {m['agree_225']:.2%}  (>= {thr['agree_225']:.1%})")
    print(f"  ref top-1 in candidate top-5        : {m['top5_recall_of_ref_top1']:.2%}")
    print(f"  softmax prob error  max / mean      : {m['max_prob_err']:.2e} / {m['mean_prob_err']:.2e}")
    if kind == "logits":
        print(f"  logit error         max / mean      : {m['max_abs_logit_err']:.2e} / {m['mean_abs_logit_err']:.2e}")
    print(f"  cosine similarity   mean / min      : {m['mean_cosine']:.6f} / {m['min_cosine']:.6f}")
    print(f"  225-class accuracy  ref -> candidate: {m['acc_225_reference']:.2%} -> {m['acc_225_candidate']:.2%}"
          f"  (drop {m['acc_drop_pp']:+.2f} pp, <= {thr['acc_drop_pp']} pp)")
    for k, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {k}")
    print("PASS" if passed else "FAIL")

    disagreements = [
        {
            "id": s["id"],
            "gt": s["gt_name"],
            "reference_top1": labels[ref_top1[i]].split(";")[-1],
            "candidate_top1": labels[cand_top1[i]].split(";")[-1],
            "reference_p": float(ref_p[i, ref_top1[i]]),
            "candidate_p": float(cand_p[i, cand_top1[i]]),
        }
        for i, s in enumerate(samples)
        if cand_top1[i] != ref_top1[i]
    ]
    report = args.report or (args.outputs.parent if args.outputs.is_file() else args.outputs) / "validation_report.json"
    report.write_text(json.dumps({"tier": args.tier, "thresholds": thr, "metrics": m, "checks": checks,
                                  "passed": passed, "disagreements": disagreements}, indent=2))
    print(f"report: {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
