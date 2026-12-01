"""Regression test: --dump-json -> --pred-json must reproduce the direct
inference numbers of eval_hard.py bit-exactly.

This guards the framework-agnostic evaluation path used for the non-YOLO
comparison arm (Faster R-CNN / FCOS / RT-DETR predictions enter the same
Hard protocol via tools/convert_coco_results.py + --pred-json).

Builds a tiny YOLO-format val split from temp/fixture_coco (mini COCO
subset; the 8 CUI_CLASSES categories are kept, everything else ignored),
then runs eval_hard.py twice with runs/rcr weights and diffs the metric
lines.

Usage (from the repo root):
    python tests/test_predjson_regression.py                # default fixture
    python tests/test_predjson_regression.py --device 0     # GPU inference
    python tests/test_predjson_regression.py --weights ... --data ...
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "temp" / "fixture_coco"
WORK = ROOT / "temp" / "reg_fixture"
DEFAULT_WEIGHTS = ROOT / "runs" / "rcr" / "ab4-rcr-fb" / "weights" / "best.pt"

# must match data/build_indoor_coco_fitted.py / the dataset yaml names order
CUI_CLASSES = ["toilet", "tv", "refrigerator", "microwave",
               "sink", "chair", "couch", "bed"]

METRIC_LINE_RES = [
    re.compile(r"^AP50=\S+ AP75=\S+ AP50-95=\S+$"),
    re.compile(r"^AP50-small=\S+ AP50-medium=\S+ AP50-large=\S+$"),
    re.compile(r"^crowd-free=\S+ crowd-partial=\S+ crowd-heavy=\S+$"),
    re.compile(r"^COCOeval AP=\S+ AP50=\S+ AP75=\S+ AP_S=\S+ AP_M=\S+ AP_L=\S+$"),
]
GT_COUNT_RE = re.compile(r"^GT boxes=(\d+) images=(\d+)", re.MULTILINE)


def build_fixture_split():
    """Create temp/reg_fixture/{val/{images,labels}, coco_indoor_reg.yaml}."""
    ann_path = FIXTURE / "annotations" / "instances_train2017.json"
    if not ann_path.exists():
        sys.exit(f"fixture annotations missing: {ann_path}")
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    cui_ids = {cid: CUI_CLASSES.index(n) for cid, n in cats.items()
               if n in CUI_CLASSES}

    imgs = {im["id"]: im for im in data["images"]}
    per_img = {}
    for a in data["annotations"]:
        iid = a["image_id"]
        if iid not in imgs or a.get("iscrowd", 0):
            continue
        if a["category_id"] not in cui_ids:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        per_img.setdefault(iid, []).append(
            (cui_ids[a["category_id"]], x, y, w, h))

    img_dir = WORK / "val" / "images"
    lbl_dir = WORK / "val" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    import cv2

    stems, n_boxes = [], 0
    for iid, im in sorted(imgs.items()):
        src = FIXTURE / "train2017" / Path(im["file_name"]).name
        if not src.exists():
            continue
        stem = src.stem
        dst = img_dir / src.name
        pixel = cv2.imread(str(src))
        if pixel is None or src.stat().st_size == 0:
            # fixture placeholders are 0-byte files: synthesize a deterministic
            # noise image so the metric lines are non-trivial and the
            # dump->reload comparison has discriminating power
            h = int(im.get("height") or 480)
            w = int(im.get("width") or 640)
            rng = np.random.default_rng(iid)
            pixel = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(dst), pixel)
        else:
            shutil.copy2(src, dst)
        lines = []
        for cls, x, y, w, h in per_img.get(iid, []):
            cx, cy = (x + w / 2) / im["width"], (y + h / 2) / im["height"]
            lines.append("%d %.6f %.6f %.6f %.6f"
                         % (cls, cx, cy, w / im["width"], h / im["height"]))
            n_boxes += 1
        (lbl_dir / (stem + ".txt")).write_text("\n".join(lines) + "\n")
        stems.append(stem)

    yaml_path = WORK / "coco_indoor_reg.yaml"
    yaml_path.write_text(
        f"path: {WORK.resolve().as_posix()}\n"
        f"train: val/images\nval: val/images\n"
        f"nc: {len(CUI_CLASSES)}\nnames: {CUI_CLASSES}\n")
    print(f"fixture split: {len(stems)} images, {n_boxes} boxes -> {WORK}")
    return yaml_path, len(stems), n_boxes


def run_eval(args):
    """Run eval_hard.py as a subprocess, return (metric lines, full stdout)."""
    cmd = [sys.executable, str(ROOT / "eval_hard.py"), "--data", str(args.data),
           "--conf", "0.001", "--device", args.device, "--imgsz", str(args.imgsz)]
    if args.pred_json:
        cmd += ["--pred-json", str(args.pred_json)]
    else:
        cmd += ["--weights", str(args.weights)]
        if args.dump_json:
            cmd += ["--dump-json", str(args.dump_json)]
    if args.no_coco:
        cmd += ["--no-coco"]
    print(">", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        sys.exit(f"eval_hard.py failed with exit code {proc.returncode}")
    lines = [ln.strip() for ln in proc.stdout.splitlines()
             if any(r.match(ln.strip()) for r in METRIC_LINE_RES)]
    return lines, proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--data", default=None,
                    help="existing YOLO-format dataset yaml (default: build the mini fixture)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--no-coco", action="store_true")
    ap.add_argument("--pred-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--dump-json", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--keep-fixture", action="store_true")
    args = ap.parse_args()

    dump_json = WORK / "reg_preds.evaljson"
    args.dump_json = dump_json
    if args.data:
        args.data = Path(args.data)
    else:
        yaml_path, n_imgs, n_boxes = build_fixture_split()
        if n_imgs == 0:
            sys.exit("fixture produced 0 images; check temp/fixture_coco")
        args.data = yaml_path

    direct_lines, direct_out = run_eval(args)
    if not direct_lines:
        sys.exit("direct inference produced no metric lines")
    m = GT_COUNT_RE.search(direct_out)
    if not m or int(m.group(1)) == 0 or int(m.group(2)) == 0:
        sys.exit(f"GT/images both must be > 0 for a meaningful test "
                 f"(got boxes={m.group(1) if m else '?'} images={m.group(2) if m else '?'})")

    reload_args = argparse.Namespace(**{**vars(args), "pred_json": dump_json})
    reload_lines, _ = run_eval(reload_args)

    print("\n--- direct inference ---")
    print("\n".join(direct_lines))
    print("--- pred-json reload ---")
    print("\n".join(reload_lines))

    ok = True
    if len(direct_lines) != len(reload_lines):
        ok = False
    else:
        for a, b in zip(direct_lines, reload_lines):
            if a != b:
                ok = False
                print(f"[DIFF] {a!r} != {b!r}")

    if ok:
        coco_check = "with COCOeval" if any("COCOeval" in ln for ln in direct_lines) \
            else "without COCOeval (pycocotools not installed)"
        print(f"\nPASS: all {len(direct_lines)} metric lines identical "
              f"bit-for-bit ({coco_check})")
    else:
        sys.exit("FAIL: pred-json metrics differ from direct inference")

    if not args.keep_fixture and not args.data:
        pass  # fixture dir intentionally left for inspection under temp/reg_fixture


if __name__ == "__main__":
    main()
