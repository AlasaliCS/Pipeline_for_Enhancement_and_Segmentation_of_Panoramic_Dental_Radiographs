import os
import glob
import cv2
import numpy as np
import tensorflow as tf
from typing import Tuple
from skimage.morphology import remove_small_objects
from skimage.measure import label
from tensorflow.keras import backend as K

# =====================================
# USER CONFIG
# =====================================

#dataset_path = "data/116_fold4" 
dataset_path = "data/tufts" 

IMAGE_DIR       = os.path.join(dataset_path, "limages")         # raw pano images
OUT_MASK_DIR    = os.path.join(dataset_path, "pseudo_masks")    # where we'll save final masks
os.makedirs(OUT_MASK_DIR, exist_ok=True)

IMG_SIZE        = (512, 512)   # (H, W) must match training
THRESHOLD       = 0.5          # probability -> binary cutoff
MIN_OBJ_AREA    = 200          # remove blobs smaller than this many pixels

# light dilation to fatten teeth (helps recall/look more like imagesF)
DILATE_ITER     = 1            # set to 0 to disable
DILATE_KERNEL   = (3, 3)       # structuring element size

# path to best Stage B model
MODEL_PATH      = dataset_path + "/non_enhanced_predcrop/ckpts_20261112-230622/non_29-09-2026.h5"

# =====================================
# HELPER FUNCS
# =====================================

def read_image(path: str, size: Tuple[int,int]) -> np.ndarray:
    """
    Load pano -> RGB -> resize -> float32 [0,1], shape (H,W,3).
    Must match training preprocessing.
    """
    im = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    im = im.astype(np.float32) / 255.0
    return im  # (H,W,3)

def remove_tiny_and_fill(bin_mask_u8: np.ndarray, min_area: int = 200) -> np.ndarray:
    """
    bin_mask_u8: (H,W) uint8 {0,255}
    returns cleaned (H,W) uint8 {0,255}:
      - remove very small objects
    """
    m = bin_mask_u8 > 127
    lbl = label(m)
    m2 = remove_small_objects(lbl, min_size=min_area)
    m2 = (m2 > 0).astype(np.uint8) * 255
    return m2

def maybe_dilate(bin_mask_u8: np.ndarray,
                 ksize=(3,3),
                 iters=1) -> np.ndarray:
    """
    Small dilation to recover edges / boost recall.
    """
    if iters <= 0:
        return bin_mask_u8
    kernel = np.ones(ksize, np.uint8)
    dil = cv2.dilate(bin_mask_u8, kernel, iterations=iters)
    return dil

def get_all_images(folder: str,
                   exts=(".png",".jpg",".jpeg",".tif",".tiff",".bmp")):
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(folder, f"*{e}")))
    return sorted(paths)

def prob_to_final_mask(prob_map: np.ndarray,
                       thr: float,
                       min_area: int,
                       ksize=(3,3),
                       iters=1) -> np.ndarray:
    """
    prob_map: (H,W) float [0..1]
    Steps:
      1. threshold -> uint8 {0,255}
      2. remove tiny blobs
      3. optional dilation to fatten shapes
    """
    raw_bin = (prob_map >= thr).astype(np.uint8) * 255
    cleaned = remove_tiny_and_fill(raw_bin, min_area=min_area)
    cleaned = maybe_dilate(cleaned, ksize=ksize, iters=iters)
    return cleaned

# =====================================
# CUSTOM OBJECTS FOR LOADING MODEL
# (needed if model was saved with custom metrics/loss)
# =====================================

def dice_coef(y_true, y_pred, smooth=1.0):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    inter = K.sum(y_true_f * y_pred_f)
    return (2. * inter + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def iou_coef(y_true, y_pred, smooth=1.0):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    inter = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - inter
    return (inter + smooth) / (union + smooth)

def dice_bce_loss(alpha=0.5):
    bce = tf.keras.losses.BinaryCrossentropy()
    def _loss(y_true, y_pred):
        return alpha * (1 - dice_coef(y_true, y_pred)) + (1 - alpha) * bce(y_true, y_pred)
    return _loss

CUSTOM_OBJECTS = {
    "dice_coef": dice_coef,
    "iou_coef": iou_coef,
    "dice_bce_loss": dice_bce_loss(0.5),
}

# =====================================
# MAIN
# =====================================

def main():
    # 1. load model
    print(f"[INFO] Loading model from {MODEL_PATH}")
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects=CUSTOM_OBJECTS,
        compile=False
    )
    model.summary()

    # 2. collect all pano images
    img_paths = get_all_images(IMAGE_DIR)
    print(f"[INFO] Found {len(img_paths)} images in {IMAGE_DIR}")

    # 3. run inference, save final mask with SAME STEM NAME
    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]

        # read/resize/normalize
        img = read_image(img_path, IMG_SIZE)      # (H,W,3) float32 [0,1]
        inp = np.expand_dims(img, axis=0)         # (1,H,W,3)

        # forward pass
        pred = model.predict(inp, verbose=0)[0]   # (H,W,1) or (H,W)
        if pred.ndim == 3:
            prob = pred[...,0]
        else:
            prob = pred

        # prob -> cleaned/dilated binary mask
        final_mask = prob_to_final_mask(
            prob_map=prob,
            thr=THRESHOLD,
            min_area=MIN_OBJ_AREA,
            ksize=DILATE_KERNEL,
            iters=DILATE_ITER,
        )
        # final_mask is uint8 {0,255} in 512x512

        # write it out using SAME STEM, to pseudo_masks/<stem>.png
        out_path = os.path.join(OUT_MASK_DIR, f"{stem}.png")
        cv2.imwrite(out_path, final_mask)

        print(f"[SAVED] {out_path}")

    print("[DONE] all pseudo masks saved.")


if __name__ == "__main__":
    main()
