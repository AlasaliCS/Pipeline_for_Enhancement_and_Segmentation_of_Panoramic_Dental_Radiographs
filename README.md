# A Multi-Stage Deep Learning Pipeline for Enhancement and Segmentation of Panoramic Dental Radiographs

## Requirements

Python 3.9 (GPU: CUDA 11.2, cuDNN 8)

```bash
pip install tensorflow==2.10.0 segmentation-models==1.0.1 albumentations==1.3.1 opencv-python==4.10.0.84 scikit-image==0.24.0 numpy==1.23.5 scikit-learn matplotlib pillow
```

## Data

Each script reads its folder from a path variable at the top of the file (`dataset_path`, `DATA_DIR` or `DATA_ROOT`). Edit it before running. Images and masks must have the same file names.

```
<train_dir>/                 training + validation images
├── original_images/         radiographs
├── enhancement_masks/       enhancement targets
├── test/                    radiographs to be enhanced
└── masks/                   ground-truth tooth masks

<test_dir>/                  held-out images
├── test/                    radiographs
└── masks/                   ground-truth tooth masks
```
### Download

| Data | Source |
|---|---|
| Dataset 1 radiographs (116) | [Mendeley Data, Abdi et al.](https://doi.org/10.17632/hxt48yk462.1) |
| Dataset 1 tooth masks | [Helli & Hamamcı](https://github.com/SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net) |
| Tufts Dental Database (1000) | [Tufts University, on request](http://tdd.ece.tufts.edu/) |

Dataset 1: run once per fold (`data/116_fold0` … `data/116_fold4`).

## Training (path = `<train_dir>`)

| Step | Script | Output |
|---|---|---|
| 1 | `stage1_enhancement.py` | Enhancement model (`modelName`); enhanced images in `images/` |
| 2 | `stage1_laplacian.py` | Laplacian-overlay images in `limages/` |
| 3 | `stage2_train.py` | Coarse model in `non_enhanced_predcrop/ckpts_<time>/` |
| 4 | `stage2_predict.py` (set `MODEL_PATH` to the step 3 model) | Coarse masks in `pseudo_masks/` |
| 5 | `stage2_crops.py` | Cropped images and masks in `stage2_crops/` |
| 6 | `stage3_train.py` | Fine model in `stage2_crops/enhanced_predcrop/ckpts_<time>/` |

## Testing (path = `<test_dir>`)

| Step | Script | Output |
|---|---|---|
| 1 | `stage1_enhancement.py` (no training; `modelName` = trained enhancement model) | `images/` |
| 2 | `stage1_laplacian.py` | `limages/` |
| 3 | `stage2_predict.py` (`MODEL_PATH` = trained coarse model) | `pseudo_masks/` |
| 4 | `stage3_predict_evaluate.py` (`STAGE2_MODEL_PATH` = trained fine model) | Final masks in `stage2_eval/full_preds/`; per-image and mean Dice, IoU, precision and recall in `stage2_eval/stage2_eval_metrics.json` |
| 5 | `evaluate.py` (optional) | Copy `masks/`, `stage2_eval/full_preds/` and `pseudo_masks/` into `compare/masks/`, `compare/full_preds/` and `compare/pseudo_masks/`; per-image and pixel-pooled metrics in `compare/results/metrics/` |

## Trained weights

Download: `<link>`
