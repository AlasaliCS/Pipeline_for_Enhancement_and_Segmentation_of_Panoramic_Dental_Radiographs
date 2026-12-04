import os
import glob
import json
import cv2
import numpy as np
import albumentations as A
import tensorflow as tf
from datetime import datetime
from typing import List, Tuple
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================

# Paths

#dataset_path = "data/116_fold4" 
dataset_path = "data/tufts" 
dataset_path = os.path.join(dataset_path, "stage2_crops") 

IMAGE_DIR = os.path.join(dataset_path, "images") 
MASK_DIR = os.path.join(dataset_path, "masks")  
PREDICTION_DIR = os.path.join(dataset_path, "enhanced_predcrop")   
os.makedirs(PREDICTION_DIR, exist_ok=True)
print(f"IMAGE_DIR {IMAGE_DIR}")
print(f"MASK_DIR {MASK_DIR}")
print(f"PREDICTION_DIR {PREDICTION_DIR}")

MODEL_NAME    = "16-04-2026.h5"   # model checkpoint filename

CONFIG = {
    "IMAGE_DIR": IMAGE_DIR,      
    "MASK_DIR":  MASK_DIR,       
    "SAVE_DIR":  PREDICTION_DIR,
    "IMG_SIZE":  (384, 384),                   # (H, W)384, 384
    "BATCH_SIZE": 4,
    "EPOCHS": 200,
    "VAL_SPLIT": 0.2,
    "SEED": 1337,
    "LR": 1e-4,
    "BACKBONE": "resnet50",                    # encoder for UNet
    "CLASSES": 1,                              # binary segmentation
    "LOSS_ALPHA": 0.5,                         # Dice-BCE mixing
    "THRESHOLD": 0.5,                          # binarization for eval/export
    "SAVE_PREDICTIONS_N": 50,                  # how many validation preds to dump
    "AUG_STRONG": True                        # set True to increase augmentation
}

os.makedirs(CONFIG["SAVE_DIR"], exist_ok=True)

# =========================
# UTILITIES
# =========================
def list_pairs(image_dir: str, mask_dir: str, exts=(".png",".jpg",".jpeg",".tif",".tiff",".bmp")) -> List[Tuple[str,str]]:
    """Match image and mask by stem."""
    img_paths = []
    for ext in exts:
        img_paths.extend(glob.glob(os.path.join(image_dir, f"*{ext}")))
    stem_to_img = {os.path.splitext(os.path.basename(p))[0]: p for p in img_paths}

    mask_paths = []
    for ext in exts:
        mask_paths.extend(glob.glob(os.path.join(mask_dir, f"*{ext}")))
    stem_to_mask = {os.path.splitext(os.path.basename(p))[0]: p for p in mask_paths}

    pairs = []
    missing = 0
    for stem, ip in stem_to_img.items():
        if stem in stem_to_mask:
            pairs.append((ip, stem_to_mask[stem]))
        else:
            missing += 1
    if missing > 0:
        print(f"[WARN] Missing masks for {missing} images.")
    return sorted(pairs)

def read_image(path: str, size: Tuple[int,int]) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    im = im.astype(np.float32) / 255.0
    return im

def read_mask(path: str, size: Tuple[int,int]) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    m = cv2.resize(m, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    m = (m > 127).astype(np.float32)  # binarize if not already
    return m[..., None]               # (H,W,1)

# =========================
# AUGMENTATION
# =========================
def build_augmentations(img_size: Tuple[int,int], strong: bool):
    base = [
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.02, scale_limit=0.1, rotate_limit=7, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.RandomBrightnessContrast(0.1, 0.1, p=0.3),
        A.GaussianBlur(blur_limit=(3,5), p=0.2),
    ]
    if strong:
        base += [
            A.OneOf([
                A.ElasticTransform(p=1.0, alpha=20, sigma=5, alpha_affine=10, border_mode=cv2.BORDER_REFLECT_101),
                A.GridDistortion(num_steps=5, distort_limit=0.2, border_mode=cv2.BORDER_REFLECT_101, p=1.0)
            ], p=0.2),
            A.CoarseDropout(max_holes=8, max_width=img_size[1]//20, max_height=img_size[0]//20, p=0.2),
        ]
    return A.Compose(base)

AUG_TRAIN = build_augmentations(CONFIG["IMG_SIZE"], CONFIG["AUG_STRONG"])
AUG_VAL   = A.Compose([])

def apply_aug(image, mask, aug):
    augmented = aug(image=image, mask=mask)
    return augmented["image"], augmented["mask"]

# =========================
# TF DATASET
# =========================
def make_dataset(pairs: List[Tuple[str,str]], img_size, batch, shuffle, aug: A.Compose):
    def _load_pair(img_path, mask_path):
        img = tf.numpy_function(lambda p: read_image(p.decode(), img_size), [img_path], tf.float32)
        mask = tf.numpy_function(lambda p: read_mask(p.decode(), img_size), [mask_path], tf.float32)
        img.set_shape((*img_size, 3))
        mask.set_shape((*img_size, 1))
        return img, mask

    def _augment(img, mask):
        def _np_aug(i, m):
            i_, m_ = apply_aug(i, m, aug)
            return i_.astype(np.float32), m_.astype(np.float32)
        img, mask = tf.numpy_function(_np_aug, [img, mask], [tf.float32, tf.float32])
        img.set_shape((*img_size, 3))
        mask.set_shape((*img_size, 1))
        return img, mask

    ds = tf.data.Dataset.from_tensor_slices(( [p[0].encode() for p in pairs], [p[1].encode() for p in pairs] ))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(pairs), seed=CONFIG["SEED"], reshuffle_each_iteration=True)
    ds = ds.map(_load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    if aug is not None and len(aug.transforms) > 0:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds

# =========================
# MODEL: UNet + ResNet50
# =========================
# Must be imported AFTER TF is ready
os.environ["SM_FRAMEWORK"] = "tf.keras"
import segmentation_models as sm
from tensorflow.keras import backend as K
from tensorflow.keras import callbacks as cb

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

def build_model(img_size, backbone, classes=1):
    preprocess = sm.get_preprocessing(backbone)
    base_inputs = tf.keras.Input(shape=(*img_size, 3))
    x = preprocess(base_inputs)
    model = sm.Unet(
        backbone_name=backbone,
        encoder_weights="imagenet",
        input_shape=(*img_size, 3),
        classes=classes,
        activation="sigmoid" if classes == 1 else "softmax",
    )
    # wrap to ensure preprocessing is in-graph (optional)
    outputs = model(x)
    return tf.keras.Model(inputs=base_inputs, outputs=outputs, name=f"unet_{backbone}")

# =========================
# TRAIN / EVAL
# =========================
def split_train_val(pairs, val_split=0.2, seed=1337):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    cut = int(len(pairs) * (1 - val_split))
    train_idx, val_idx = idx[:cut], idx[cut:]
    train_pairs = [pairs[i] for i in train_idx]
    val_pairs   = [pairs[i] for i in val_idx]
    return train_pairs, val_pairs

def dice_bce_loss(alpha=0.5):
    bce = tf.keras.losses.BinaryCrossentropy()
    def _loss(y_true, y_pred):
        return alpha * (1 - dice_coef(y_true, y_pred)) + (1 - alpha) * bce(y_true, y_pred)
    return _loss

def evaluate_on_dataset(model, ds, threshold=0.5):
    y_true_all = []
    y_pred_all = []
    for imgs, masks in ds:
        preds = model.predict(imgs, verbose=0)
        preds_bin = (preds >= threshold).astype(np.uint8)
        y_true_all.append(masks.numpy().astype(np.uint8).reshape(-1))
        y_pred_all.append(preds_bin.reshape(-1))
    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    eps = 1e-6
    dice = (2*tp + eps) / (2*tp + fp + fn + eps)
    iou  = (tp + eps) / (tp + fp + fn + eps)
    prec = (tp + eps) / (tp + fp + eps)
    rec  = (tp + eps) / (tp + fn + eps)
    return {"TP":int(tp),"TN":int(tn),"FP":int(fp),"FN":int(fn),
            "Dice":float(dice),"IoU":float(iou),"Precision":float(prec),"Recall":float(rec)}

def save_predictions(model, pairs, out_dir, img_size, n=30, threshold=0.5):
    os.makedirs(out_dir, exist_ok=True)
    sample = pairs[:n]
    for img_path, mask_path in sample:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        img = read_image(img_path, img_size)
        mask = read_mask(mask_path, img_size)
        pred = model.predict(img[None, ...], verbose=0)[0]
        pred_bin = (pred >= threshold).astype(np.uint8) * 255

        # stack preview
        vis = np.hstack([
            (img*255).astype(np.uint8),
            np.repeat(mask, 3, axis=2)*255,
            np.repeat(pred_bin, 3, axis=2)
        ])
        cv2.imwrite(os.path.join(out_dir, f"{stem}_vis.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_dir, f"{stem}_pred.png"), pred_bin)

# =========================
# OPTIONAL: POST-PROCESSING
# (Fill holes, remove tiny blobs)
# =========================
from skimage.morphology import remove_small_objects
from skimage.measure import label

def post_process_mask(bin_mask: np.ndarray, min_area: int = 200):
    """
    bin_mask: (H,W) uint8 {0,255}
    """
    m = (bin_mask > 127)
    lbl = label(m)
    m2 = remove_small_objects(lbl, min_size=min_area)
    m2 = (m2 > 0).astype(np.uint8)*255
    return m2

def export_predictions_with_postproc(model, pairs, out_dir, img_size, threshold=0.5, min_area=200):
    os.makedirs(out_dir, exist_ok=True)
    for img_path, _ in pairs:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        img = read_image(img_path, img_size)
        pred = model.predict(img[None, ...], verbose=0)[0]
        pred_bin = (pred[...,0] >= threshold).astype(np.uint8)*255
        pred_pp  = post_process_mask(pred_bin, min_area=min_area)
        cv2.imwrite(os.path.join(out_dir, f"{stem}_pred_pp.png"), pred_pp)


def plot_detailed_history(history, save_path):
    # Set up a 1x4 grid (one for each metric: IoU, Dice, Accuracy, and potentially Loss or F1)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    metrics = [
        ('iou_coef', 'IOU'),
        ('dice_coef', 'Dice Coef'),
        ('accuracy', 'Accuracy'),
        ('loss', 'Loss') # You can swap this with F1 if you implement it
    ]
    
    epochs = range(len(history.history['loss']))

    for i, (key, name) in enumerate(metrics):
        if key in history.history:
            # Plot Training
            axes[i].plot(epochs, history.history[key], color='goldenrod', label=f'Training {name}')
            # Plot Validation
            val_key = f'val_{key}'
            if val_key in history.history:
                axes[i].plot(epochs, history.history[val_key], color='crimson', label=f'Validation {name}')
            
            axes[i].set_title(f'Training and validation: {name}')
            axes[i].set_xlabel('Epochs')
            axes[i].set_ylabel(name)
            axes[i].legend(loc='lower right')
            axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Detailed grid plot saved to: {save_path}")
    plt.close()
  
# =========================
# MAIN
# =========================
def main():
    print(json.dumps(CONFIG, indent=2))
    pairs = list_pairs(CONFIG["IMAGE_DIR"], CONFIG["MASK_DIR"])
    assert len(pairs) > 0, "No (image, mask) pairs found."

    train_pairs, val_pairs = split_train_val(pairs, CONFIG["VAL_SPLIT"], CONFIG["SEED"])
    print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    train_ds = make_dataset(train_pairs, CONFIG["IMG_SIZE"], CONFIG["BATCH_SIZE"], True, AUG_TRAIN)
    val_ds   = make_dataset(val_pairs,   CONFIG["IMG_SIZE"], CONFIG["BATCH_SIZE"], False, AUG_VAL)

    model = build_model(CONFIG["IMG_SIZE"], CONFIG["BACKBONE"], CONFIG["CLASSES"])
    model.summary()

    optimizer = tf.keras.optimizers.Adam(learning_rate=CONFIG["LR"])
    
    model.compile(optimizer=optimizer,
                  loss=dice_bce_loss(CONFIG["LOSS_ALPHA"]),
                  metrics=[dice_coef, iou_coef])

    run_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    ckpt_dir = os.path.join(CONFIG["SAVE_DIR"], f"ckpts_{run_tag}")
    log_dir  = os.path.join(CONFIG["SAVE_DIR"], f"logs_{run_tag}")
    
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    cbs = [
        cb.ModelCheckpoint(os.path.join(ckpt_dir, MODEL_NAME),
                           monitor="val_dice_coef", mode="max",
                           save_best_only=True, save_weights_only=False, verbose=1),
        cb.EarlyStopping(monitor="val_dice_coef", mode="max", patience=70, restore_best_weights=True), #patience=30
        cb.ReduceLROnPlateau(monitor="val_dice_coef", mode="max", factor=0.5, patience=15, verbose=1),
        cb.TensorBoard(log_dir=log_dir)
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=CONFIG["EPOCHS"],
        callbacks=cbs
    )
    
    # 2. Generate and save the diagram
    grid_plot_path = os.path.join(CONFIG["SAVE_DIR"], f"metrics_grid_{run_tag}.png")
    plot_detailed_history(history, grid_plot_path)

    # Final eval
    metrics = evaluate_on_dataset(model, val_ds, CONFIG["THRESHOLD"])
    with open(os.path.join(CONFIG["SAVE_DIR"], f"val_metrics_{run_tag}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Validation metrics:", metrics)

    # Save some predictions side-by-side
    preds_dir = os.path.join(CONFIG["SAVE_DIR"], f"preds_{run_tag}")
    save_predictions(model, val_pairs, preds_dir, CONFIG["IMG_SIZE"], CONFIG["SAVE_PREDICTIONS_N"], CONFIG["THRESHOLD"])

    # Optional: full export with post-processing
    #export_predictions_with_postproc(model, val_pairs, os.path.join(CONFIG["SAVE_DIR"], f"preds_pp_{run_tag}"),
    #                                  CONFIG["IMG_SIZE"], CONFIG["THRESHOLD"], min_area=200)

if __name__ == "__main__":
    main()
