"""Convert a standard COCO results json into the evaluator-native json
consumed by ``eval_hard.py --pred-json``.

Input ``--results`` is the standard detection-results format produced by
``mmdet test --format-only`` or the RT-DETR export script:
    [{"image_id": 3, "category_id": 6, "bbox": [x, y, w, h], "score": 0.87}, ...]

Mappings (must stay consistent with tools/build_coco_ann_from_yolo.py):
* image_id    -> stem, via ``--ann`` (the val annotations json) images[].file_name
* category_id -> 0-based class, via ``--names`` (the dataset yaml's names
  order, i.e. category_id - 1); if --names is omitted, falls back to the
  sorted category ids of the ann json.

Output bbox is converted to xyxy so the evaluator's internal representation
is identical to the direct-inference path (dump->reload regression: tests/
test_predjson_regression.py).

Usage:
    python tools/convert_coco_results.py \
        --results runs/det/frcnn-s0/frcnn.bbox.json \
        --ann datasets/coco_indoor/annotations/val.json \
        --names datasets/coco_indoor/coco_indoor.yaml \
        --out runs/det/frcnn-s0/preds.evaljson
"""
import argparse
import json
from pathlib import Path


def load_names(names_arg, ann):
    """0-based class list, either from the dataset yaml or from ann ids."""
    if names_arg:
        p = Path(names_arg)
        if p.suffix == ".yaml":
            import yaml
            d = yaml.safe_load(p.read_text())
            return list(d["names"])
        return [s.strip() for s in p.read_text().split(",") if s.strip()]
    ids = sorted(c["id"] for c in ann["categories"])
    names = {c["id"]: c["name"] for c in ann["categories"]}
    return [names[i] for i in ids]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--ann", required=True, help="val annotations json (image_id -> file_name)")
    ap.add_argument("--names", default=None,
                    help="dataset yaml or comma-separated names file "
                         "(0-based class order; default: sorted ann category ids)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ann = json.loads(Path(args.ann).read_text())
    id2stem = {im["id"]: Path(im["file_name"]).stem for im in ann["images"]}
    names = load_names(args.names, ann)
    name2idx = {n: i for i, n in enumerate(names)}

    # report any category the names list cannot place: that would silently
    # shift classes and corrupt every number after it
    cat2name = {c["id"]: c["name"] for c in ann["categories"]}
    for cid, cname in cat2name.items():
        if cname not in name2idx:
            raise SystemExit(
                f"category '{cname}' (id {cid}) not in names list; "
                f"pass --names with the training class order")

    results = json.loads(Path(args.results).read_text())
    detections, skipped = [], 0
    for r in results:
        stem = id2stem.get(r["image_id"])
        if stem is None:
            skipped += 1
            continue
        x, y, w, h = r["bbox"]
        detections.append({
            "stem": stem,
            "score": float(r["score"]),
            "category": name2idx[cat2name[int(r["category_id"])]],
            "bbox": [float(x), float(y), float(x + w), float(y + h)],
        })
    if skipped:
        print(f"[warn] {skipped} results with unknown image_id skipped")

    doc = {
        "images": sorted(id2stem.values()),
        "detections": detections,
        "names": names,
    }
    Path(args.out).write_text(json.dumps(doc))
    print(f"converted: {len(detections)} detections -> {args.out} "
          f"({len(names)} classes: {', '.join(names)})")


if __name__ == "__main__":
    main()
