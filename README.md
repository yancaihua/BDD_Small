# BDD_Small

`BDD_Small` is a 10,000-image urban traffic small-object detection dataset derived directly from the official **BDD100K** 100K-image 2D object detection release (`bdd100k_images_100k`, `bdd100k_labels_images_train.json`, and `bdd100k_labels_images_val.json`).

All images retain their native **`1280 × 720`** pixel resolution and **original official BDD100K filenames** (`<8hex>-<8hex>.jpg`) without any offline resizing or pre-split data augmentation.

---

## 1. Official Source & Split Mapping

To support reproducible evaluation and direct traceability back to the official BDD100K splits:

| Split | Images | Official BDD100K Source | Total Instances | Small Objects (`area < 32² px²`) | Small Ratio |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `train` | 7,000 | Official `train` (`69,863` annotated images) | 194,160 | 122,391 | 63.04% |
| `valid` | 2,000 | Official `train` (disjoint from `train`) | 56,289 | 35,645 | 63.32% |
| `test` | 1,000 | Official `val` (`10,000` images; official test labels unreleased) | 28,390 | 17,940 | 63.19% |
| **Total** | **10,000** | **Official `train` + `val`** | **278,839** | **175,976** | **63.11%** |

### Zero-Leakage Guarantee
1. **Mutually exclusive sampling by official image ID**: `train` (7,000) and `valid` (2,000) were sampled without replacement from the official BDD100K training set, while `test` (1,000) was sampled exclusively from the official BDD100K validation set. Pairwise image-filename overlap across `train`, `valid`, and `test` is **0** (`train ∩ valid = 0`, `train ∩ test = 0`, `valid ∩ test = 0`).
2. **No pre-split augmentation**: No offline data augmentation or synthetic copies were generated prior to splitting. All augmentations (e.g., Mosaic, HSV jitter, random translation/scaling, horizontal flipping) are applied **online only to the `train` split** during model training.
3. **Traceable split manifests**: The exact official image filenames for each split are provided in `splits/train.txt`, `splits/valid.txt`, and `splits/test.txt`.

---

## 2. Directory Structure

```text
BDD_Small/
├── BDD_Small.yaml
├── README.md
├── splits/
│   ├── train.txt          # 7,000 official image filenames
│   ├── valid.txt          # 2,000 official image filenames
│   └── test.txt           # 1,000 official image filenames
├── train/
│   ├── images/            # 7,000 original 1280×720 .jpg images
│   └── labels/            # 7,000 YOLO .txt annotation files
├── valid/
│   ├── images/            # 2,000 original 1280×720 .jpg images
│   └── labels/            # 2,000 YOLO .txt annotation files
└── test/
    ├── images/            # 1,000 original 1280×720 .jpg images
    └── labels/            # 1,000 YOLO .txt annotation files
```

---

## 3. Categories (9 Urban Traffic Classes)

`BDD_Small` retains 9 urban road-scene object categories (excluding the `train` rail-vehicle class from the 10 official BDD100K detection categories), matching `BDD_Small.yaml`:

| Class ID | Name |
| :---: | :--- |
| `0` | `car` |
| `1` | `bus` |
| `2` | `truck` |
| `3` | `person` |
| `4` | `rider` |
| `5` | `bike` |
| `6` | `motor` |
| `7` | `traffic_light` |
| `8` | `traffic_sign` |

---

## 4. Annotation Format & Original-Scale COCO Evaluation

* **Label format**: Standard YOLO normalized coordinates (`class_id x_center y_center width height`), computed directly against the native `1280 × 720` image dimensions.
* **Preserving original bounding-box areas for $AP_s$ and $AR_s$**:
  1. Images remain stored on disk at `1280 × 720` without offline downsampling.
  2. When constructing the COCO ground-truth JSON, normalized `(width, height)` values are multiplied by the native image dimensions (`1280 × 720`) to recover exact original pixel-space areas ($\text{area}_{\text{orig}} < 32^2 = 1{,}024\ \text{px}^2$ for small objects).
  3. During inference with `imgsz=640`, images are resized online via aspect-ratio-preserving letterbox scaling, and predicted bounding boxes are inversely transformed back to the original `1280 × 720` coordinate space (removing letterbox padding and rescaling) prior to `pycocotools.cocoeval.COCOeval`. Thus, both ground truth and predictions are evaluated in the unified `1280 × 720` pixel space.

---

## 5. Verification Against Official BDD100K Splits

Anyone can verify that `BDD_Small` matches the official BDD100K splits with zero cross-split leakage by checking `splits/train.txt`, `splits/valid.txt`, and `splits/test.txt` against the official `bdd100k_labels_images_train.json` and `bdd100k_labels_images_val.json`:

```python
import json
from pathlib import Path

splits = {
    name: set(Path(f"splits/{name}.txt").read_text().splitlines())
    for name in ("train", "valid", "test")
}

assert len(splits["train"] & splits["valid"]) == 0
assert len(splits["train"] & splits["test"]) == 0
assert len(splits["valid"] & splits["test"]) == 0

official_train = {x["name"] for x in json.load(open("bdd100k_labels_images_train.json", encoding="utf-8"))}
official_val = {x["name"] for x in json.load(open("bdd100k_labels_images_val.json", encoding="utf-8"))}

assert splits["train"].issubset(official_train)
assert splits["valid"].issubset(official_train)
assert splits["test"].issubset(official_val)
```

---

## 6. Official Source & Citation

* Official BDD100K portal: [https://www.bdd100k.com/](https://www.bdd100k.com/)
* Official BDD100K data distribution: [https://dl.yf.io/bdd100k/](https://dl.yf.io/bdd100k/)

All underlying images and original annotations belong to the official BDD100K release and remain subject to the official BDD100K license terms. If you use `BDD_Small` or the official BDD100K annotations, please cite:

```bibtex
@inproceedings{yu2020bdd100k,
  title={BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning},
  author={Yu, Fisher and Chen, Haofeng and Wang, Xin and Xian, Wenqi and Chen, Yingying and Liu, Fangchen and Madhavan, Vashisht and Darrell, Trevor},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={2636--2645},
  year={2020}
}
```
