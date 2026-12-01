"""Generate COCO-format annotation json files from a YOLO-format dataset.

MMDetection and RT-DETR train from COCO json annotations, but coco_indoor
ships YOLO labels only. This script materializes ``annotations/{train,val}.json``
next to the dataset root, deterministic in every field:

* image ids follow the sorted image filename order (1-based)
* category_id = 1 + YOLO class index, so tools/convert_coco_results.py can
  map any detector's predictions back to the 0-based YOLO class space
  losslessly (train this detector on these jsons, export its COCO results,
  convert, then evaluate with ``eval_hard.py --pred-json``)

Usage:
    python tools/build_coco_ann_from_yolo.py \
        --data datasets/coco_indoor/coco_indoor.yaml [--splits train val]
"""
import argparse
import json
import os
import sys
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="YOLO dataset yaml (path/train/val/names)")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args()

    import cv2
    import yaml

    d = yaml.safe_load(Path(args.data).read_text())
    root = Path(d["path"])
    if not root.exists():  # yaml 'path' may be stale relative to this cwd
        root = Path(args.data).resolve().parent / d["path"]
    names = list(d["names"])

    (root / "annotations").mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        split_rel = d.get(split)  # e.g. "train/images"
        img_dir = root / split_rel
        lbl_dir = root / split_rel.replace("images", "labels")

        images, annotations = [], []
        img_id = 0
        ann_id = 1
        for img in sorted(img_dir.glob("*")):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            im = cv2.imread(str(img))
            if im is None:
                print(f"[warn] unreadable image skipped: {img}", file=sys.stderr)
                continue
            h, w = im.shape[:2]
            img_id += 1
            # file_name relative to the dataset root so mmdet/RT-DETR can
            # join it with data_prefix/img_path='' directly
            file_name = f"{split_rel}/{img.name}"
            images.append({"id": img_id, "file_name": file_name,
                           "width": int(w), "height": int(h)})
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if len(p) < 5:
                        continue
                    cls, cx, cy, bw, bh = map(float, p[:5])
                    x1 = (cx - bw / 2) * w
                    y1 = (cy - bh / 2) * h
                    aw, ah = bw * w, bh * h
                    annotations.append({
                        "id": ann_id, "image_id": img_id,
                        "category_id": int(cls) + 1,
                        "bbox": [round(x1, 4), round(y1, 4),
                                 round(aw, 4), round(ah, 4)],
                        "area": round(aw * ah, 4),
                        "iscrowd": 0,
                        "segmentation": [],
                    })
                    ann_id += 1

        doc = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(names)],
        }
        out = root / "annotations" / f"{split}.json"
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc))
        # atomic rename: concurrent slurm array members never observe a
        # half-written annotation json
        os.replace(tmp, out)
        n_cls = {c: sum(1 for a in annotations if a["category_id"] == c)
                 for c in range(1, len(names) + 1)}
        print(f"{split}: {len(images)} images, {len(annotations)} boxes -> {out}")
        print(f"  per-class: " + ", ".join(f"{names[c-1]}={n}" for c, n in n_cls.items()))


if __name__ == "__main__":
    main()
