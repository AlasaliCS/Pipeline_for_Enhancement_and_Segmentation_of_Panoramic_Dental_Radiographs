import os
import glob
import json
import cv2
import numpy as np

# =========================
# CONFIG
# =========================
 
#DATA_ROOT = "data/116_fold4" 
DATA_ROOT = "data/tufts" 

IMG_DIR          = os.path.join(DATA_ROOT, "limages")        # full pano images
GT_MASK_DIR      = os.path.join(DATA_ROOT, "masks")          # your ground-truth masks
PRED_MASK_DIR    = os.path.join(DATA_ROOT, "pseudo_masks")   # stage1 predicted masks (postprocessed)

OUT_IMG_DIR      = os.path.join(DATA_ROOT, "stage2_crops", "images")
OUT_GT_DIR       = os.path.join(DATA_ROOT, "stage2_crops", "masks")
os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_GT_DIR,  exist_ok=True)

OUT_META_JSON    = os.path.join(DATA_ROOT, "stage2_crops", "crop_meta.json")

# all inputs will be resized to this first (your main pipeline size)
BASE_SIZE_HW     = (512, 512)   # (H,W)

# crops will be resized to this for Stage 2 training
STAGE2_SIZE_HW   = (384, 384)   # (H,W); must match Stage2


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

def read_pano_512(path, out_hw):
    """
    Read pano as RGB uint8, resize to out_hw=(H,W), return uint8 RGB.
    """
    img_bgr = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = out_hw
    img_rgb = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA)
    return img_rgb  # uint8 (H,W,3)

def read_mask_512(path, out_hw):
    """
    Read mask as grayscale uint8 0..255, resize with NEAREST.
    """
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    h, w = out_hw
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m  # uint8 (H,W)

def to_bin01(mask_u8):
    """
    mask_u8: uint8 0..255 -> uint8 {0,1}
    """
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

def expand_box_10pct(box, full_hw):
    """
    Expand tight bbox by 10% in each direction, clamp to [0,H-1]/[0,W-1].
    box: (ymin,xmin,ymax,xmax)
    full_hw: (H_full, W_full)
    """
    ymin, xmin, ymax, xmax = box
    H_full, W_full = full_hw

    box_h = ymax - ymin + 1
    box_w = xmax - xmin + 1

    pad_h = int(0.020 * box_h)
    pad_w = int(0.010 * box_w)

    ymin_pad = max(0, ymin - pad_h)
    xmin_pad = max(0, xmin - pad_w)
    ymax_pad = min(H_full - 1, ymax + pad_h)
    xmax_pad = min(W_full - 1, xmax + pad_w)

    return (ymin_pad, xmin_pad, ymax_pad, xmax_pad)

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
    If mask, use INTER_NEAREST. Else use INTER_AREA.
    """
    h, w = out_hw
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    if img.ndim == 2:
        return cv2.resize(img, (w, h), interpolation=interp)
    else:
        return cv2.resize(img, (w, h), interpolation=interp)


# =========================
# MAIN PIPE
# =========================

def main():
    pano_paths = list_images(IMG_DIR)

    meta_recs = []  # metadata for each sample (for paste-back later)

    total = 0
    saved = 0
    skipped_empty_pred = 0

    for pano_path in pano_paths:
        total += 1
        stem = stem_of(pano_path)

        # find GT mask path and pred mask path with same stem
        gt_path = None
        pred_path = None
        for ext in (".png",".jpg",".jpeg",".tif",".tiff",".bmp"):
            cand_gt = os.path.join(GT_MASK_DIR,   stem + ext)
            cand_pr = os.path.join(PRED_MASK_DIR, stem + ext)
            if gt_path is None and os.path.exists(cand_gt):
                gt_path = cand_gt
            if pred_path is None and os.path.exists(cand_pr):
                pred_path = cand_pr

        # if either missing, skip this image
        if gt_path is None or pred_path is None:
            continue

        # read pano->512, gt->512, pred->512
        pano_512 = read_pano_512(pano_path, BASE_SIZE_HW)    # (512,512,3) uint8
        gt_512   = read_mask_512(gt_path,   BASE_SIZE_HW)    # (512,512)   uint8
        pred_512 = read_mask_512(pred_path, BASE_SIZE_HW)    # (512,512)   uint8

        # binarize pred for bbox
        pred_bin = to_bin01(pred_512)  # {0,1}
        raw_box  = bbox_from_mask(pred_bin)

        if raw_box is None:
            # pred mask is empty => can't crop
            skipped_empty_pred += 1
            continue

        # expand by 10%
        padded_box = expand_box_10pct(raw_box, BASE_SIZE_HW)  # (ymin,xmin,ymax,xmax)

        # crop pano and GT using the *padded* box
        pano_crop = crop_box(pano_512, padded_box)  # uint8 RGB
        gt_crop   = crop_box(gt_512,   padded_box)  # uint8 mask

        # resize crops to STAGE2_SIZE_HW for Stage2 training
        pano_stage2 = resize_hw(pano_crop, STAGE2_SIZE_HW, is_mask=False)  # (384,384,3) uint8
        gt_stage2   = resize_hw(gt_crop,   STAGE2_SIZE_HW, is_mask=True)   # (384,384)   uint8

        # save them (as .png)
        out_img_path = os.path.join(OUT_IMG_DIR, f"{stem}.png")
        out_gt_path  = os.path.join(OUT_GT_DIR,  f"{stem}.png")

        # convert pano back to BGR for cv2.imwrite
        pano_bgr = cv2.cvtColor(pano_stage2, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_img_path, pano_bgr)
        cv2.imwrite(out_gt_path,  gt_stage2)

        # record meta for paste-back after Stage2 inference
        rec = {
            "stem": stem,
            "orig_image_path": pano_path,
            "gt_mask_path": gt_path,
            "pred_mask_path": pred_path,
            "base_size_hw": BASE_SIZE_HW,
            "stage2_size_hw": STAGE2_SIZE_HW,

            # raw tight box from Stage1 pred
            "raw_box_pred": {
                "ymin": raw_box[0],
                "xmin": raw_box[1],
                "ymax": raw_box[2],
                "xmax": raw_box[3],
            },

            # padded box actually used to crop & train Stage2
            "padded_box_pred": {
                "ymin": padded_box[0],
                "xmin": padded_box[1],
                "ymax": padded_box[2],
                "xmax": padded_box[3],
            },

            # shape of the padded crop BEFORE resizing to 384
            "pano_crop_shape_hw": [
                int(pano_crop.shape[0]),
                int(pano_crop.shape[1])
            ],
        }

        meta_recs.append(rec)
        saved += 1

    # write JSON metadata so we can paste Stage2 preds back later
    with open(OUT_META_JSON, "w") as f:
        json.dump({
            "total_seen": total,
            "saved": saved,
            "skipped_empty_pred": skipped_empty_pred,
            "records": meta_recs
        }, f, indent=2)

    print("=================================")
    print(f"Total images scanned:    {total}")
    print(f"Saved crops:             {saved}")
    print(f"Skipped (empty pred):    {skipped_empty_pred}")
    print(f"Stage2 image dir:        {OUT_IMG_DIR}")
    print(f"Stage2 mask dir:         {OUT_GT_DIR}")
    print(f"Metadata JSON:           {OUT_META_JSON}")
    print("Done.")

if __name__ == "__main__":
    main()
