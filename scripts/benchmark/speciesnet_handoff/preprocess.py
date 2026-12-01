#!/usr/bin/env python3
"""SpeciesNet classifier preprocessing: standalone reference (numpy + Pillow only).

Reimplements `speciesnet.classifier.SpeciesNetClassifier.preprocess()` (the
"always_crop" path the fine-tuned model was trained and evaluated with) without
torch/torchvision, so it can be ported line by line to the device.

Pipeline (image -> model input):
  1. Decode to RGB, uint8, HWC. No EXIF rotation is applied.
  2. Convert to float32 in [0, 1]: x = u8 / 255.
  3. Crop the normalized bbox [xmin, ymin, width, height]:
       top = int(ymin * H), left = int(xmin * W),
       h   = int(height * H), w  = int(width * W)
     (Python int() truncates toward zero; regions outside the image are zero.)
  4. Resize the crop to 480 x 480. The aspect ratio is NOT kept: the crop is
     stretched. Bilinear, half-pixel centres (align_corners=False), no
     antialiasing; source coordinates below 0 are clamped to 0.
  5. Quantize back to uint8: u8 = trunc(x * 255.999).
  6. Model input: float32(u8 / 255), shape [1, 480, 480, 3] (NHWC, RGB).

Usage as a library:
    from preprocess import load_image, preprocess_crop, to_model_input
    u8 = preprocess_crop(load_image("img.jpg"), [xmin, ymin, w, h])  # (480, 480, 3) uint8
    x = to_model_input(u8)                                            # (1, 480, 480, 3) float32

Usage as a script (writes the 480x480 uint8 crop as PNG):
    python preprocess.py IMAGE XMIN YMIN WIDTH HEIGHT OUT.png
"""
from __future__ import annotations

import sys

import numpy as np
from PIL import Image

IMG_SIZE = 480


def load_image(path) -> np.ndarray:
    """RGB uint8 HWC, exactly as `PIL.Image.open(path).convert("RGB")`."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def crop_box(height: int, width: int, bbox_norm) -> tuple[int, int, int, int]:
    """(top, left, crop_h, crop_w) in pixels, using SpeciesNet's truncation."""
    xmin, ymin, bw, bh = bbox_norm
    return int(ymin * height), int(xmin * width), int(bh * height), int(bw * width)


def _crop(img: np.ndarray, top: int, left: int, ch: int, cw: int) -> np.ndarray:
    h, w = img.shape[:2]
    out = np.zeros((ch, cw, img.shape[2]), dtype=img.dtype)
    y0, y1 = max(top, 0), min(top + ch, h)
    x0, x1 = max(left, 0), min(left + cw, w)
    if y1 > y0 and x1 > x0:
        out[y0 - top : y1 - top, x0 - left : x1 - left] = img[y0:y1, x0:x1]
    return out


def _linear_indices(in_size: int, out_size: int):
    scale = np.float32(in_size) / np.float32(out_size)
    dst = np.arange(out_size, dtype=np.float32)
    src = scale * (dst + np.float32(0.5)) - np.float32(0.5)
    src = np.maximum(src, np.float32(0.0))
    i0 = src.astype(np.int64)  # floor, since src >= 0
    i1 = np.minimum(i0 + 1, in_size - 1)
    l1 = (src - i0.astype(np.float32)).astype(np.float32)
    l0 = (np.float32(1.0) - l1).astype(np.float32)
    return i0, i1, l0, l1


def resize_bilinear(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Bilinear resize of a float32 HWC image, align_corners=False, no antialias."""
    h, w = img.shape[:2]
    y0, y1, wy0, wy1 = _linear_indices(h, size)
    x0, x1, wx0, wx1 = _linear_indices(w, size)
    rows = img[y0] * wy0[:, None, None] + img[y1] * wy1[:, None, None]
    return (rows[:, x0] * wx0[None, :, None] + rows[:, x1] * wx1[None, :, None]).astype(np.float32)


def preprocess_crop(img_u8: np.ndarray, bbox_norm) -> np.ndarray:
    """Full image (uint8 HWC) + normalized bbox -> (480, 480, 3) uint8 crop."""
    h, w = img_u8.shape[:2]
    top, left, ch, cw = crop_box(h, w, bbox_norm)
    if ch <= 0 or cw <= 0:
        raise ValueError(f"degenerate crop {ch}x{cw} for bbox {bbox_norm}")
    x = img_u8.astype(np.float32) / np.float32(255.0)
    x = resize_bilinear(_crop(x, top, left, ch, cw))
    return (x * np.float32(255.999)).astype(np.uint8)


def to_model_input(crop_u8: np.ndarray) -> np.ndarray:
    """(480, 480, 3) uint8 -> (1, 480, 480, 3) float32 in [0, 1]."""
    return (crop_u8[None] / 255.0).astype(np.float32)


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print(__doc__)
        sys.exit(2)
    image, *box, out = sys.argv[1:]
    Image.fromarray(preprocess_crop(load_image(image), [float(v) for v in box])).save(out)
    print(f"wrote {out}")
