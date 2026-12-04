import os
import glob
import json
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix

# =========================
# CONFIG
# =========================
 
#DATA_ROOT = "data/116_fold4" 
DATA_ROOT = "data/tufts"  

IMG_DIR          = os.path.join(DATA_ROOT, "limages")        # full pano images
GT_MASK_DIR      = os.path.join(DATA_ROOT, "masks")          # GT masks (512-style)
PRED_MASK_DIR    = os.path.join(DATA_ROOT, "pseudo_masks")   # Stage1 predicted masks (postprocessed bin-ish)

# Stage2 model (trained on 384x384 crops)
STAGE2_MODEL_PATH = os.path.join(DATA_ROOT, "stage2_crops/enhanced_predcrop/ckpts_20261113-000542/16-04-2026.h5")

# Model input size for Stage 2
STAGE2_SIZE_HW   = (384, 384)   # (H,W) MUST match what Stage2 trained on

# Full-frame working size (what Stage1 and GT are in)
BASE_SIZE_HW     = (512, 512)   # (H,W)

# output dirs
EVAL_OUT_DIR     = os.path.join(DATA_ROOT, "stage2_eval")
FULL_MASK_DIR    = os.path.join(EVAL_OUT_DIR, "full_preds")       # final 512x512 mask after paste-back
PREVIEW_DIR      = os.path.join(EVAL_OUT_DIR, "preview_overlay")  # color overlay for sanity
os.makedirs(FULL_MASK_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

THRESHOLD        = 0.5   # Stage2 prob -> binary cutoff
EPS              = 1e-6
MIN_VIS_ALPHA    = 0.4   # overlay alpha for preview

# =========================
# HELPERS
# =========================

def list_images(folder, exts=(".png",".jpg",".jpeg",".tif",".tiff",".bmp")):
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(folder, f"*{e}")))
    return sorted(paths)

def stem_of(path):
    return os.path.splitext(os.path.basename(path))[0]

def read_pano_resized(path, out_hw):
    """
    Read pano as RGB uint8, resize to out_hw=(H,W).
    Returns uint8 RGB (H,W,3).
    """
    img_bgr = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = out_hw
    img_rgb = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA)
    return img_rgb

def read_mask_resized(path, out_hw):
    """
    Read mask as grayscale uint8 0..255, resize with NEAREST.
    Returns uint8 (H,W).
    """
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    h, w = out_hw
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m

def to_bin01(mask_u8):
    """uint8 0..255 -> uint8 {0,1}"""
    return (mask_u8 > 127).astype(np.uint8)

def bbox_from_mask(bin01):
    """
    bin01: (H,W) uint8 {0,1}
    -> (ymin,xmin,ymax,xmax) or None if empty
    """
    ys, xs = np.where(bin01 > 0)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())

def crop_box(img, box):
    """
    img: (H,W,...) or (H,W)
    box: (ymin,xmin,ymax,xmax)
    returns cropped copy
    """
    (ymin, xmin, ymax, xmax) = box
    return img[ymin:ymax+1, xmin:xmax+1].copy()

def resize_hw(img, out_hw, is_mask=False):
    """
    img: np array HxW or HxWxC
    out_hw: (H,W)
    If mask, use NEAREST. Else AREA.
    """
    h, w = out_hw
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    if img.ndim == 2:
        return cv2.resize(img, (w, h), interpolation=interp)
    else:
        return cv2.resize(img, (w, h), interpolation=interp)

def paste_stage2_back(stage2_prob_map, box_pred, full_hw=(512,512), thresh=0.5):
    """
    stage2_prob_map: (Hc,Wc) float [0..1]  (this is Stage2 output resized BACK
                     from 384x384 to crop size already)
    box_pred: (ymin,xmin,ymax,xmax) in full frame coordinates
    full_hw: (H_full, W_full)
    thresh: probability threshold

    Returns:
        full_mask_bin (H_full,W_full) uint8 {0,255}
        full_mask_prob(H_full,W_full) float32 [0..1]
    """
    H_full, W_full = full_hw
    ymin, xmin, ymax, xmax = box_pred
    crop_h = ymax - ymin + 1
    crop_w = xmax - xmin + 1

    # full-frame buffers
    full_mask_prob = np.zeros((H_full, W_full), dtype=np.float32)
    full_mask_bin  = np.zeros((H_full, W_full), dtype=np.uint8)

    # paste prob map in place
    full_mask_prob[ymin:ymax+1, xmin:xmax+1] = stage2_prob_map

    # threshold
    crop_bin = (stage2_prob_map >= thresh).astype(np.uint8) * 255
    full_mask_bin[ymin:ymax+1, xmin:xmax+1] = crop_bin

    return full_mask_bin, full_mask_prob

def compute_metrics(gt_full_u8, pred_full_u8):
    """
    Both gt_full_u8, pred_full_u8 are uint8 masks in 0..255 (512x512).
    Convert to 0/1, then compute Dice, IoU, Precision, Recall.
    """
    gt_bin   = (gt_full_u8 > 127).astype(np.uint8)
    pred_bin = (pred_full_u8 > 127).astype(np.uint8)

    # confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        gt_bin.reshape(-1), pred_bin.reshape(-1),
        labels=[0,1]
    ).ravel()

    # safe math
    tp_f = float(tp)
    fp_f = float(fp)
    fn_f = float(fn)

    dice = (2 * tp_f + EPS) / (2 * tp_f + fp_f + fn_f + EPS)
    iou  = (tp_f + EPS) / (tp_f + fp_f + fn_f + EPS)
    prec = (tp_f + EPS) / (tp_f + fp_f + EPS)
    rec  = (tp_f + EPS) / (tp_f + fn_f + EPS)

    return {
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "Dice": dice, "IoU": iou, "Precision": prec, "Recall": rec,
    }

def make_preview(rgb_full_512, gt_full_u8, pred_full_u8, alpha=0.4):
    """
    Build a color overlay preview (BGR for saving with cv2):
      - base pano
      - GT contour (green)
      - Pred contour (blue/red-ish)
    """
    # convert pano RGB -> BGR for OpenCV coloring
    base_bgr = cv2.cvtColor(rgb_full_512, cv2.COLOR_RGB2BGR)

    # extract contours
    gt_cnts, _   = cv2.findContours((gt_full_u8>127).astype(np.uint8)*255,
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pr_cnts, _   = cv2.findContours((pred_full_u8>127).astype(np.uint8)*255,
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    vis = base_bgr.copy()
    cv2.drawContours(vis, gt_cnts, -1, (0,255,0), 1)   # GT = green
    cv2.drawContours(vis, pr_cnts, -1, (255,0,0), 1)   # Pred = blue/red-ish

    # optional alpha blend of pred mask as heat
    pred_color = np.zeros_like(base_bgr, dtype=np.uint8)
    pred_mask255 = (pred_full_u8 > 127).astype(np.uint8)*255
    pred_color[:,:,2] = pred_mask255  # show pred in red channel
    blended = cv2.addWeighted(vis, 1.0, pred_color, alpha, 0)

    return blended


# =========================
# MAIN EVAL PIPE
# =========================

def main():
    # load Stage2 model once
    print(f"[INFO] Loading Stage2 model from {STAGE2_MODEL_PATH}")
    stage2_model = tf.keras.models.load_model(STAGE2_MODEL_PATH, compile=False)

    pano_paths = list_images(IMG_DIR)

    metrics_list = []
    skipped_empty = 0
    processed = 0

    for pano_path in pano_paths:
        stem = stem_of(pano_path)

        # locate matching GT + Stage1 pred mask
        gt_path = None
        pred1_path = None
        for ext in (".png",".jpg",".jpeg",".tif",".tiff",".bmp"):
            cand_gt   = os.path.join(GT_MASK_DIR, stem + ext)
            cand_pred = os.path.join(PRED_MASK_DIR, stem + ext)
            if (gt_path is None) and os.path.exists(cand_gt):
                gt_path = cand_gt
            if (pred1_path is None) and os.path.exists(cand_pred):
                pred1_path = cand_pred

        if gt_path is None or pred1_path is None:
            # can't evaluate this sample if we don't have all pieces
            continue

        # read pano/gt/stage1 to 512x512 space
        pano_512   = read_pano_resized(pano_path, BASE_SIZE_HW)    # (512,512,3) uint8
        gt_full512 = read_mask_resized(gt_path,   BASE_SIZE_HW)    # (512,512)   uint8
        pred1_512  = read_mask_resized(pred1_path, BASE_SIZE_HW)   # (512,512)   uint8

        # get bbox from stage1 pred
        pred1_bin = to_bin01(pred1_512)  # {0,1}
        box = bbox_from_mask(pred1_bin)
        if box is None:
            skipped_empty += 1
            continue
        ymin, xmin, ymax, xmax = box

        # crop pano according to Stage1 box
        crop_rgb = crop_box(pano_512, box)  # uint8 RGB (crop_h, crop_w, 3)

        # resize crop -> 384x384 for Stage2
        crop_rgb_resized = resize_hw(crop_rgb, STAGE2_SIZE_HW, is_mask=False)  # uint8 RGB (384,384,3)

        # normalize to float32 [0,1] (same as training input pipeline)
        stage2_in = crop_rgb_resized.astype(np.float32) / 255.0
        stage2_in = np.expand_dims(stage2_in, axis=0)  # (1,384,384,3)

        # run Stage2
        pred2_prob_384 = stage2_model.predict(stage2_in, verbose=0)[0]
        # pred2_prob_384: (384,384,1) or (384,384)
        if pred2_prob_384.ndim == 3:
            pred2_prob_384 = pred2_prob_384[...,0]

        # now upsample Stage2 output BACK to the crop box size in 512x512 space
        crop_h = ymax - ymin + 1
        crop_w = xmax - xmin + 1
        pred2_prob_crop = cv2.resize(
            pred2_prob_384.astype(np.float32),
            (crop_w, crop_h),
            interpolation=cv2.INTER_LINEAR
        )  # float32 [0,1], shape (crop_h,crop_w)

        # paste into blank 512x512 frame
        pred_full_bin512, pred_full_prob512 = paste_stage2_back(
            pred2_prob_crop,
            box,
            full_hw=BASE_SIZE_HW,
            thresh=THRESHOLD
        )

        # compute metrics vs GT in full frame
        m = compute_metrics(gt_full512, pred_full_bin512)
        m["stem"] = stem
        metrics_list.append(m)
        processed += 1

        # save final mask + preview
        final_mask_path = os.path.join(FULL_MASK_DIR, f"{stem}.png")
        cv2.imwrite(final_mask_path, pred_full_bin512)

        preview_bgr = make_preview(pano_512, gt_full512, pred_full_bin512, alpha=MIN_VIS_ALPHA)
        preview_path = os.path.join(PREVIEW_DIR, f"{stem}_preview.png")
        cv2.imwrite(preview_path, preview_bgr)

        print(f"[OK] {stem} Dice={m['Dice']:.4f} IoU={m['IoU']:.4f}")

    # summarize
    if processed > 0:
        dices = [d["Dice"] for d in metrics_list]
        ious  = [d["IoU"] for d in metrics_list]
        precs = [d["Precision"] for d in metrics_list]
        recs  = [d["Recall"] for d in metrics_list]

        mean_dice = float(np.mean(dices))
        mean_iou  = float(np.mean(ious))
        mean_prec = float(np.mean(precs))
        mean_rec  = float(np.mean(recs))

        summary = {
            "processed": processed,
            "skipped_empty_bbox": skipped_empty,
            "mean_Dice": mean_dice,
            "mean_IoU": mean_iou,
            "mean_Precision": mean_prec,
            "mean_Recall": mean_rec,
        }
    else:
        summary = {
            "processed": 0,
            "skipped_empty_bbox": skipped_empty,
            "mean_Dice": 0.0,
            "mean_IoU": 0.0,
            "mean_Precision": 0.0,
            "mean_Recall": 0.0,
        }

    # dump per-image + summary
    os.makedirs(EVAL_OUT_DIR, exist_ok=True)
    with open(os.path.join(EVAL_OUT_DIR, "stage2_eval_metrics.json"), "w") as f:
        json.dump({
            "summary": summary,
            "per_image": metrics_list,
        }, f, indent=2)

    print("====================================")
    print("EVAL SUMMARY")
    print(f"Processed images:    {summary['processed']}")
    print(f"Skipped (no bbox):   {summary['skipped_empty_bbox']}")
    print(f"Mean Dice:           {summary['mean_Dice']:.4f}")
    print(f"Mean IoU:            {summary['mean_IoU']:.4f}")
    print(f"Mean Precision:      {summary['mean_Precision']:.4f}")
    print(f"Mean Recall:         {summary['mean_Recall']:.4f}")
    print("------------------------------------")
    print(f"Full-size preds saved in: {FULL_MASK_DIR}")
    print(f"Overlay previews in:      {PREVIEW_DIR}")
    print(f"Metrics JSON:             {os.path.join(EVAL_OUT_DIR, 'stage2_eval_metrics.json')}")
    print("Done.")

if __name__ == "__main__":
    main()
