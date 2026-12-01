"""Copy shared COCO annotations with category ids shifted from 1..N to 0..N-1.

The official RT-DETR v1 CocoDetection uses category_id directly as its training
label when remap_mscoco_category=False. Keep the shared MMDetection annotations
unchanged; prediction export adds 1 again for the shared evaluation pipeline.
"""
import argparse
import json
import os
from pathlib import Path


def prepare(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists() and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return
    doc = json.loads(source.read_text(encoding="utf-8"))
    category_ids = {category["id"] for category in doc["categories"]}
    if category_ids != set(range(1, len(doc["categories"]) + 1)):
        raise ValueError(f"{source}: expected dense category ids 1..N")
    for annotation in doc["annotations"]:
        if annotation["category_id"] not in category_ids:
            raise ValueError(f"{source}: unknown category id {annotation['category_id']}")
        annotation["category_id"] -= 1
    for category in doc["categories"]:
        category["id"] -= 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(doc), encoding="utf-8")
    os.replace(temporary, destination)
    print(f"RT-DETR: {source} -> {destination} (labels 0..{len(category_ids)-1})",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    annotation_dir = args.data_root / "annotations"
    for split in ("train", "val"):
        prepare(annotation_dir / f"{split}.json",
                annotation_dir / "rtdetr" / f"{split}.json")


if __name__ == "__main__":
    main()
