#!/usr/bin/env python3
# make_laplacian_overlay_dataset.py
#
# For every image in data/images:
#   - load grayscale
#   - resize to 512x512
#   - compute Laplacian edges
#   - normalize Laplacian to 0..255
#   - blend: 70% grayscale + 30% Laplacian
#   - save to data/limages/ with the SAME filename
#
# You can then train a standard 1-channel model on data/limages + data/masks.

import cv2
import numpy as np
from pathlib import Path


#DATA_DIR = Path("data/116_fold4") 
DATA_DIR = Path("data/tufts") 

IN_DIR   = DATA_DIR / "images"
OUT_DIR  = DATA_DIR / "limages"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_H, IMG_W = 512, 512  # must match your training size

def norm_to_u8(arr):
    arr = arr.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx > mn:
        arr = (arr - mn) / (mx - mn)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return (arr * 255.0).clip(0,255).astype(np.uint8)

def load_gray_resized(p, hw=(512,512)):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise RuntimeError(f"Could not read {p}")
    g = cv2.resize(g, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return g  # uint8 0..255

def laplacian_map(gray_u8):
    # Laplacian on uint8 gives float32 edges
    lap = cv2.Laplacian(gray_u8, cv2.CV_32F, ksize=3)
    lap_u8 = norm_to_u8(lap)  # normalize to 0..255
    return lap_u8

def main():
    imgs = sorted(list(IN_DIR.glob("*")))
    print(f"Found {len(imgs)} images in {IN_DIR}")

    for img_path in imgs:
        # 1. grayscale resized
        gray_512 = load_gray_resized(img_path, hw=(IMG_H, IMG_W))  # uint8 (512,512)

        # 2. Laplacian edge map (uint8 0..255)
        lap_u8 = laplacian_map(gray_512)

        # 3. Overlay blend: 70% grayscale + 30% laplacian
        overlay = cv2.addWeighted(gray_512, 0.7, lap_u8, 0.3, 0)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        # 4. Save with SAME filename in data/limages
        out_path = OUT_DIR / img_path.name
        cv2.imwrite(str(out_path), overlay)

        print(f"{img_path.name} -> {out_path}")

    print("Done. Check data/limages/ for Laplacian-overlay images.")

if __name__ == "__main__":
    main()
