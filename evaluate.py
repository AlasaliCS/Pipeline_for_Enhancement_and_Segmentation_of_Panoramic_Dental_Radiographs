
#!/usr/bin/env python3
"""
Segmentation Metrics Comparator (NO-ARGS version, 512x512)
=========================================================

- Compares `data/compare/full_preds` and `data/compare/pseudo_masks` against GT `data/compare/masks`
- Resizes BOTH GT and predictions to 512x512 (nearest-neighbor) before binarization (threshold=0.5)
- Computes per-image metrics + macro/micro averages (Dice, IoU, Precision, Recall, Specificity, Accuracy, F1, MCC)
- Saves CSVs to `data/compare/results/metrics`

Run:
    python seg_metrics_compare.py
"""

import math
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter

import numpy as np
from PIL import Image
import csv

# --- Hard-coded settings (no CLI args) ---

#DATA_ROOT = "data/116_fold4/test" 
DATA_ROOT = "data/tufts"  

GT_DIR = Path(DATA_ROOT + "/compare/masks")
PRED_SPECS = [(Path(DATA_ROOT + "/compare/full_preds"), "full"),
              (Path(DATA_ROOT + "/compare/pseudo_masks"), "pseudo")]
OUT_DIR = Path(DATA_ROOT + "/compare/results/metrics")

THRESHOLD = 0.5
RESIZE_TO = 512  # (set to 0 to disable)

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pgm", ".pbm", ".ppm"}


def read_gray(path: Path) -> np.ndarray:
    """Read an image as grayscale float32 in [0, 1]."""
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def resize_to_square_nn(arr: np.ndarray, size: int) -> np.ndarray:
    """Resize array to (size, size) using nearest-neighbor (preserves hard labels)."""
    if size <= 0:
        return arr
    if arr.shape == (size, size):
        return arr
    im = Image.fromarray(arr)
    im = im.resize((size, size), resample=Image.NEAREST)
    return np.asarray(im, dtype=arr.dtype)


def to_binary(mask: np.ndarray, threshold: float) -> np.ndarray:
    """Binarize a grayscale mask in [0,1] using threshold in [0,1]. Returns {0,1} uint8."""
    return (mask >= threshold).astype(np.uint8)


def resize_like(pred: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Resize prediction to match target HxW using nearest-neighbor."""
    ph, pw = pred.shape
    th, tw = target_shape
    if (ph, pw) == (th, tw):
        return pred
    img = Image.fromarray(pred)
    img = img.resize((tw, th), resample=Image.NEAREST)
    return np.asarray(img, dtype=pred.dtype)


def confusion(y_true_bin: np.ndarray, y_pred_bin: np.ndarray) -> Tuple[int, int, int, int]:
    """Return TP, FP, TN, FN as ints. Inputs are {0,1} arrays of same shape."""
    y_true = y_true_bin.astype(np.uint8)
    y_pred = y_pred_bin.astype(np.uint8)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, fp, tn, fn


def metrics_from_conf(tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
    """Compute common metrics. Edge-case conventions:
       - If both GT and prediction are empty: Dice/IoU/Prec/Rec/Spec = 1.0, MCC = 0.0
       - If a denominator is zero otherwise, metric = 0.0
    """
    no_gt_pos = (tp + fn) == 0
    no_pred_pos = (tp + fp) == 0
    empty_empty = no_gt_pos and no_pred_pos

    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else (1.0 if empty_empty else 0.0)
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else (1.0 if empty_empty else 0.0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if empty_empty else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if empty_empty else 0.0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else (1.0 if empty_empty else 0.0)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    f1 = dice
    bal_acc = 0.5 * (recall + specificity)

    denom = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = ((tp * tn) - (fp * fn)) / denom if denom != 0 else 0.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(bal_acc),
        "f1": float(f1),
        "mcc": float(mcc),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def list_images(folder: Path) -> Dict[str, Path]:
    """Return mapping: stem -> Path for images in folder with allowed extensions."""
    mapping: Dict[str, Path] = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
            mapping[p.stem] = p
    return mapping


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def eval_one_pred_dir(gt_dir: Path, pred_dir: Path, threshold: float, out_dir: Path, tag: str, resize_to: int) -> Dict[str, object]:
    """Evaluate a single prediction folder vs ground-truth `gt_dir`.
       Resizes BOTH GT and predictions to `resize_to` (square) before binarization.
       Returns a dict with summary stats and file counts."""
    gt_map = list_images(gt_dir)
    pr_map = list_images(pred_dir)

    gt_stems = set(gt_map.keys())
    pr_stems = set(pr_map.keys())
    common = sorted(gt_stems & pr_stems)
    missing_pred = sorted(gt_stems - pr_stems)
    extra_pred = sorted(pr_stems - gt_stems)

    per_image_rows: List[Dict[str, object]] = []
    sum_tp = sum_fp = sum_tn = sum_fn = 0

    for stem in common:
        gt_path = gt_map[stem]
        pr_path = pr_map[stem]

        gt = read_gray(gt_path)
        pr = read_gray(pr_path)

        # Resize both to fixed square, then binarize
        if resize_to and resize_to > 0:
            gt = resize_to_square_nn(gt, resize_to)
            pr = resize_to_square_nn(pr, resize_to)

        gt_bin = to_binary(gt, threshold)
        pr_bin = to_binary(pr, threshold)

        # Safety: enforce same shape
        pr_bin = resize_like(pr_bin, gt_bin.shape)

        tp, fp, tn, fn = confusion(gt_bin, pr_bin)
        mets = metrics_from_conf(tp, fp, tn, fn)

        row = {
            "image": stem,
            "dice": mets["dice"],
            "iou": mets["iou"],
            "precision": mets["precision"],
            "recall": mets["recall"],
            "specificity": mets["specificity"],
            "accuracy": mets["accuracy"],
            "balanced_accuracy": mets["balanced_accuracy"],
            "f1": mets["f1"],
            "mcc": mets["mcc"],
            "tp": mets["tp"],
            "fp": mets["fp"],
            "tn": mets["tn"],
            "fn": mets["fn"],
        }
        per_image_rows.append(row)

        sum_tp += tp; sum_fp += fp; sum_tn += tn; sum_fn += fn

    macro_fields = ["dice", "iou", "precision", "recall", "specificity", "accuracy", "balanced_accuracy", "f1", "mcc"]
    macro = {k: float(np.mean([r[k] for r in per_image_rows])) if per_image_rows else float("nan") for k in macro_fields}
    micro = metrics_from_conf(sum_tp, sum_fp, sum_tn, sum_fn) if per_image_rows else {
        "dice": float("nan"), "iou": float("nan"), "precision": float("nan"), "recall": float("nan"),
        "specificity": float("nan"), "accuracy": float("nan"), "balanced_accuracy": float("nan"),
        "f1": float("nan"), "mcc": float("nan")
    }

    per_image_path = out_dir / f"per_image_{tag}.csv"
    per_fields = ["image"] + macro_fields + ["tp", "fp", "tn", "fn"]
    write_csv(per_image_path, per_image_rows, per_fields)

    unmatched_dir = out_dir / "unmatched_lists"
    write_csv(unmatched_dir / f"missing_pred_{tag}.csv", [{"stem": s} for s in missing_pred], ["stem"])
    write_csv(unmatched_dir / f"extra_pred_{tag}.csv",   [{"stem": s} for s in extra_pred],   ["stem"])

    return {
        "tag": tag,
        "n_gt": len(gt_stems),
        "n_pred": len(pr_stems),
        "n_common": len(common),
        "n_missing_pred": len(missing_pred),
        "n_extra_pred": len(extra_pred),
        "macro": macro,
        "micro": {k: v for k, v in micro.items() if k not in ("tp", "fp", "tn", "fn")},
        "micro_counts": {"tp": sum_tp, "fp": sum_fp, "tn": sum_tn, "fn": sum_fn},
        "per_image_csv": str(per_image_path),
    }


def run():
    print("=== Segmentation Metrics Comparator (NO-ARGS) ===")
    print(f"GT_DIR       : {GT_DIR.resolve()}")
    print(f"PRED_SPECS   : {[str(p.resolve()) + ':' + tag for p, tag in PRED_SPECS]}")
    print(f"OUT_DIR      : {OUT_DIR.resolve()}")
    print(f"THRESHOLD    : {THRESHOLD}")
    print(f"RESIZE_TO    : {RESIZE_TO} (square, NEAREST)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries: List[Dict[str, object]] = []
    for pdir, tag in PRED_SPECS:
        print(f"\nEvaluating: {pdir} (tag={tag}) vs GT: {GT_DIR}")
        summary = eval_one_pred_dir(GT_DIR, pdir, THRESHOLD, OUT_DIR, tag, RESIZE_TO)
        summaries.append(summary)

    # Save combined summary CSV
    summary_rows = []
    for s in summaries:
        row = {
            "tag": s["tag"],
            "n_gt": s["n_gt"],
            "n_pred": s["n_pred"],
            "n_common": s["n_common"],
            "n_missing_pred": s["n_missing_pred"],
            "n_extra_pred": s["n_extra_pred"],
            "macro_dice": s["macro"]["dice"],
            "macro_iou": s["macro"]["iou"],
            "macro_precision": s["macro"]["precision"],
            "macro_recall": s["macro"]["recall"],
            "macro_specificity": s["macro"]["specificity"],
            "macro_accuracy": s["macro"]["accuracy"],
            "macro_balanced_accuracy": s["macro"]["balanced_accuracy"],
            "macro_f1": s["macro"]["f1"],
            "macro_mcc": s["macro"]["mcc"],
            "micro_dice": s["micro"]["dice"],
            "micro_iou": s["micro"]["iou"],
            "micro_precision": s["micro"]["precision"],
            "micro_recall": s["micro"]["recall"],
            "micro_specificity": s["micro"]["specificity"],
            "micro_accuracy": s["micro"]["accuracy"],
            "micro_balanced_accuracy": s["micro"]["balanced_accuracy"],
            "micro_f1": s["micro"]["f1"],
            "micro_mcc": s["micro"]["mcc"],
            "tp": s["micro_counts"]["tp"],
            "fp": s["micro_counts"]["fp"],
            "tn": s["micro_counts"]["tn"],
            "fn": s["micro_counts"]["fn"],
            "per_image_csv": s["per_image_csv"],
        }
        summary_rows.append(row)

    if summaries:
        fields = list(summary_rows[0].keys())
        write_csv(OUT_DIR / "summary_metrics.csv", summary_rows, fields)

    print("\n=== Summary (macro- and micro-averages) ===")
    for s in summaries:
        tag = s["tag"]
        macro = s["macro"]
        micro = s["micro"]
        def fmt(x): 
            try: 
                return f"{x:.4f}" 
            except Exception: 
                return str(x)
        print(f"\n[{tag}]  matched={s['n_common']}  (missing_pred={s['n_missing_pred']}, extra_pred={s['n_extra_pred']})")
        print("  Macro ", " ".join([f"{k.capitalize().replace('_',' ')}={fmt(macro[k])}" for k in ["dice","iou","precision","recall","specificity","accuracy","mcc"]]))
        print("  Micro ", " ".join([f"{k.capitalize().replace('_',' ')}={fmt(micro[k])}" for k in ["dice","iou","precision","recall","specificity","accuracy","mcc"]]))


if __name__ == "__main__":
    run()
