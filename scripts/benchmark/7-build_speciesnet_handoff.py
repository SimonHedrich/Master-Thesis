#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "speciesnet>=5.0",
#   "numpy>=1.26",
#   "pillow>=10.0",
#   "onnx>=1.17.0",
#   "onnxruntime>=1.20.0",
# ]
# ///
"""
Build a self-contained hand-off bundle of the fine-tuned SpeciesNet classifier,
for porting it to the AX Visio (Qualcomm QCS605) and validating the port.

Runs on the host that holds `data/real/` and the frozen benchmark export
(`scripts/benchmark/exports/speciesnet/`, from `1-export_models.py`), i.e. the
gpu-server. Uses PEP 723 for the same reason as `1b-convert_and_verify.py`:
`speciesnet` needs Python < 3.13 and must stay out of the project lockfile.

What it does:
  1. Loads the original SpeciesNet v4.0.3a classifier (the base model of the
     fine-tune) and the fine-tuned `best.pt` into it, so the exported graphs can be
     cross-checked against the training-time model.
  2. Samples a reference set from the real test split (2 crops per class) and a
     calibration set of 1 crop per class from the real train split, falling back
     to the synthetic train split for the classes with no real train images, seed 42. Skips
     images with a non-trivial EXIF orientation (ambiguous on other decoders)
     and crops under 32 px.
  3. Preprocesses every crop with SpeciesNet's own `preprocess()` (authoritative,
     saved as the PNG crops) and with the bundle's standalone
     `tools/preprocess.py`, and records how far the two differ.
  4. Runs the TorchScript export (fp32, CPU) to get the reference logits, and
     records the deviation of ONNX Runtime and of the native PyTorch model.
  5. Copies the model files, labels, the 2498 -> 225 class projection, the ONNX
     operator inventory, the tools from `scripts/benchmark/speciesnet_handoff/`,
     and writes `build_report.json`.

Usage:
    uv run --script scripts/benchmark/7-build_speciesnet_handoff.py
    uv run --script scripts/benchmark/7-build_speciesnet_handoff.py --per-class-ref 2 --per-class-calib 1

Output:
    scripts/benchmark/exports/speciesnet-axvisio/   (gitignored; zip it to share)
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
EXPORT = REPO / "scripts/benchmark/exports/speciesnet"
TOOLS_SRC = REPO / "scripts/benchmark/speciesnet_handoff"
CHECKPOINT = (
    REPO / "scripts/training/teacher_finetune/model_exports"
    / "teacher-finetune-ff0.75-bs64-20260909-231034/best.pt"
)
BASE_MODEL = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"
CLASSES_225 = REPO / "reports/classes_225.csv"
ANN = {
    "test": REPO / "data/real/annotations_test.json",
    "train": REPO / "data/real/annotations_train.json",
    "synthetic_train": REPO / "data/synthetic/annotations_train.json",
}
SEED = 42
MIN_CROP_PX = 32

sys.path.insert(0, str(TOOLS_SRC))
import preprocess as pp  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def leaf_to_225_table(labels: list[str]) -> tuple[np.ndarray, list[str], list[dict]]:
    """Same species -> genus -> family priority as compute_probs_225 in
    scripts/dataset_quality/7-filter_speciesnet.py."""
    rows = list(csv.DictReader(CLASSES_225.open(encoding="utf-8")))
    by_gs, by_genus, by_family = {}, {}, {}
    for i, r in enumerate(rows):
        parts = r["scientific_name"].strip().lower().split()
        level = r["level"].strip()
        if level == "species" and len(parts) >= 2:
            by_gs[f"{parts[0]} {' '.join(parts[1:])}"] = i
        elif level == "genus" and parts:
            by_genus[parts[0]] = i
        elif level == "family" and parts:
            by_family[parts[0]] = i
    table = np.full(len(labels), -1, dtype=np.int64)
    via = [""] * len(labels)
    for leaf, lab in enumerate(labels):
        p = lab.split(";")
        if len(p) < 6:
            continue
        family, genus, species = p[3].lower().strip(), p[4].lower().strip(), p[5].lower().strip()
        for key, lookup, name in ((f"{genus} {species}", by_gs, "species"), (genus, by_genus, "genus"), (family, by_family, "family")):
            if key in lookup:
                table[leaf], via[leaf] = lookup[key], name
                break
    return table, via, rows


def select(splits: list[str], per_class: int, rng: random.Random) -> list[dict]:
    """Sample per_class crops per class, trying each annotation file in order and
    falling back to the next one for classes the earlier files cannot fill."""
    picked = []
    need = None
    for split in splits:
        coco = json.loads(ANN[split].read_text())
        images = {im["id"]: im for im in coco["images"]}
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        if need is None:
            need = {cid: per_class for cid in cats}
        by_cat = collections.defaultdict(list)
        for a in coco["annotations"]:
            by_cat[a["category_id"]].append(a)
        for cid in sorted(cats):
            anns = by_cat.get(cid, [])
            rng.shuffle(anns)
            for a in anns:
                if need[cid] == 0:
                    break
                im = images[a["image_id"]]
                path = REPO / im["file_name"]
                x, y, w, h = a["bbox"]
                if w < MIN_CROP_PX or h < MIN_CROP_PX or not path.exists():
                    continue
                with Image.open(path) as raw:
                    if raw.getexif().get(0x0112, 1) != 1 or raw.size != (im["width"], im["height"]):
                        continue
                picked.append({"ann": a, "image": im, "path": path, "cat_name": cats[cid], "split": split})
                need[cid] -= 1
    for cid, n in need.items():
        if n:
            print(f"  ! {splits}: class {cid} is short by {n} crops")
    picked.sort(key=lambda p: p["ann"]["category_id"])
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "scripts/benchmark/exports/speciesnet-axvisio")
    ap.add_argument("--per-class-ref", type=int, default=2)
    ap.add_argument("--per-class-calib", type=int, default=1)
    args = ap.parse_args()

    import onnx
    import onnxruntime as ort
    import torch
    from speciesnet import SpeciesNet
    from speciesnet.utils import BBox

    torch.set_grad_enabled(False)
    t0 = time.time()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    for d in ("model", "reference/crops", "reference/images", "calibration/crops", "tools"):
        (out / d).mkdir(parents=True)

    # ── models ────────────────────────────────────────────────────────────────
    manifest = json.loads((EXPORT / "manifest.json").read_text())
    for fmt, meta in manifest["artifacts"].items():
        assert sha256(EXPORT / meta["path"]) == meta["sha256"], f"{fmt} export does not match its manifest"
    ckpt_sha = sha256(CHECKPOINT)
    print(f"checkpoint {CHECKPOINT.name} sha256={ckpt_sha[:16]}…")

    clf = SpeciesNet(BASE_MODEL, components="classifier", geofence=False).classifier
    labels = [clf.labels[i] for i in range(len(clf.labels))]  # {idx: label} dict
    assert len(labels) == manifest["num_classes"], len(labels)
    native = clf.model.to("cpu").eval()
    native.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model"])
    ts = torch.jit.load(str(EXPORT / "model.torchscript"), map_location="cpu").eval()
    sess = ort.InferenceSession(str(EXPORT / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_in = sess.get_inputs()[0].name

    for name in ("model.onnx", "model.slim.onnx", "model.torchscript", "manifest.json", "gate.json"):
        shutil.copy2(EXPORT / name, out / "model" / name)
    (out / "model/labels.txt").write_text("\n".join(labels) + "\n")
    shutil.copy2(CLASSES_225, out / "model/classes_225.csv")
    table, via, classes = leaf_to_225_table(labels)
    np.save(out / "model/leaf_to_225.npy", table)
    with (out / "model/leaf_to_225.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["leaf_idx", "idx_225", "matched_at", "leaf_label", "class_225"])
        for i, lab in enumerate(labels):
            w.writerow([i, table[i], via[i], lab, classes[table[i]]["common_name"] if table[i] >= 0 else ""])
    unreachable = [classes[i]["common_name"] for i in range(225) if i not in set(table.tolist())]
    print(f"leaf->225: {int((table >= 0).sum())} leaves mapped, {len(unreachable)} classes unreachable")

    g = onnx.load(str(EXPORT / "model.onnx"), load_external_data=False)
    ops = collections.Counter(n.op_type for n in g.graph.node)
    io = lambda vs: [(v.name, [d.dim_value for d in v.type.tensor_type.shape.dim]) for v in vs]  # noqa: E731
    (out / "model/onnx_ops.txt").write_text(
        f"opset: {[(o.domain or 'ai.onnx', o.version) for o in g.opset_import]}\n"
        f"inputs: {io(g.graph.input)}\noutputs: {io(g.graph.output)}\nnodes: {len(g.graph.node)}\n"
        f"first node: {g.graph.node[0].op_type} {list(g.graph.node[0].attribute and [onnx.helper.get_attribute_value(a) for a in g.graph.node[0].attribute])}\n\n"
        + "\n".join(f"{n:>5}  {op}" for op, n in ops.most_common()) + "\n"
    )

    # ── samples ───────────────────────────────────────────────────────────────
    rng = random.Random(SEED)
    sets = {
        "reference": select(["test"], args.per_class_ref, rng),
        "calibration": select(["train", "synthetic_train"], args.per_class_calib, rng),
    }
    pre_stats = {"samples": 0, "exact": 0, "max_abs_diff": 0, "differing_pixels": 0}
    report: dict = {"sets": {}}

    for set_name, picks in sets.items():
        prefix = "ref" if set_name == "reference" else "cal"
        samples, inputs = [], []
        for k, p in enumerate(picks, 1):
            a, im = p["ann"], p["image"]
            sid = f"{prefix}_{k:04d}"
            x, y, w, h = a["bbox"]
            bbox = [x / im["width"], y / im["height"], w / im["width"], h / im["height"]]
            with Image.open(p["path"]) as raw:
                rgb = raw.convert("RGB")
            u8 = clf.preprocess(rgb, bboxes=[BBox(*bbox)])[0].arr
            mine = pp.preprocess_crop(np.asarray(rgb), bbox)
            diff = np.abs(mine.astype(np.int16) - u8.astype(np.int16))
            pre_stats["samples"] += 1
            pre_stats["exact"] += int(diff.max() == 0)
            pre_stats["max_abs_diff"] = max(pre_stats["max_abs_diff"], int(diff.max()))
            pre_stats["differing_pixels"] += int((diff > 0).sum())
            Image.fromarray(u8).save(out / set_name / "crops" / f"{sid}.png")
            s = {
                "id": sid,
                "crop": f"crops/{sid}.png",
                "bbox_norm_xywh": bbox,
                "bbox_px_xywh": a["bbox"],
                "image_size_wh": [im["width"], im["height"]],
                "gt_idx_225": a["category_id"] - 1,
                "gt_name": p["cat_name"],
                "gt_scientific": classes[a["category_id"] - 1]["scientific_name"],
                "source": im.get("source"),
                "split": p["split"],
            }
            if set_name == "reference":
                img_name = f"{sid}{p['path'].suffix.lower()}"
                shutil.copy2(p["path"], out / "reference/images" / img_name)
                s["image"] = f"images/{img_name}"
            samples.append(s)
            inputs.append((u8 / 255.0).astype(np.float32))
        x_all = np.stack(inputs)
        print(f"{set_name}: {len(samples)} crops, running models …")

        if set_name == "reference":
            ref = np.stack([ts(torch.from_numpy(x_all[i : i + 1])).numpy()[0] for i in range(len(x_all))])
            nat = np.stack([native(torch.from_numpy(x_all[i : i + 1])).numpy()[0] for i in range(len(x_all))])
            onx = np.stack([sess.run(None, {onnx_in: x_all[i : i + 1]})[0][0] for i in range(len(x_all))])
            np.save(out / "reference/reference_logits.npy", ref.astype(np.float32))
            probs = torch.softmax(torch.from_numpy(ref).double(), 1).numpy()
            p225 = np.zeros((len(ref), 225))
            np.add.at(p225.T, table[table >= 0], probs[:, table >= 0].T)
            pred225 = p225.argmax(1)
            gt = np.array([s["gt_idx_225"] for s in samples])
            for i, s in enumerate(samples):
                top5 = np.argsort(-probs[i])[:5]
                s["reference_top5"] = [{"leaf_idx": int(j), "name": labels[j].split(";")[-1], "p": round(float(probs[i, j]), 6)} for j in top5]
                s["reference_top1_225"] = classes[pred225[i]]["common_name"]
            report["backend_parity_vs_torchscript"] = {
                "native_pytorch_max_abs_logit": float(np.abs(nat - ref).max()),
                "onnxruntime_max_abs_logit": float(np.abs(onx - ref).max()),
                "native_top1_agreement": float((nat.argmax(1) == ref.argmax(1)).mean()),
                "onnxruntime_top1_agreement": float((onx.argmax(1) == ref.argmax(1)).mean()),
            }
            report["reference_accuracy"] = {
                "acc_225_top1": float((pred225 == gt).mean()),
                "gt_class_unreachable_share": float(np.isin(gt, [i for i in range(225) if i not in set(table.tolist())]).mean()),
            }
        (out / set_name / "samples.json").write_text(json.dumps(samples, indent=1))
        report["sets"][set_name] = {"n": len(samples), "classes": len({s["gt_idx_225"] for s in samples})}

    for f in ("preprocess.py", "run_reference.py", "make_raw_inputs.py", "validate.py"):
        shutil.copy2(TOOLS_SRC / f, out / "tools" / f)
    shutil.copy2(TOOLS_SRC / "README.md", out / "README.md")

    report.update({
        "checkpoint": str(CHECKPOINT.relative_to(REPO)),
        "checkpoint_sha256": ckpt_sha,
        "base_model": BASE_MODEL,
        "unreachable_classes": unreachable,
        "preprocess_parity_standalone_vs_speciesnet": pre_stats,
        "seed": SEED,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "onnxruntime": ort.__version__,
                     "numpy": np.__version__},
        "seconds": round(time.time() - t0, 1),
    })
    (out / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("backend_parity_vs_torchscript", "reference_accuracy", "preprocess_parity_standalone_vs_speciesnet", "sets")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
