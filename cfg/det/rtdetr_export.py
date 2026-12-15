"""Export RT-DETR val-set predictions as a standard COCO results json
(run FROM the RT-DETR repo root, det_cmp env).

    python <this_repo>/cfg/det/rtdetr_export.py \
        --config configs/rtdetr/rtdetr_r18vd_indoor.yml \
        --checkpoint output/.../last.pth \
        --out rtdetr-s0_results.json [--device cuda:0]

Prefers the EMA weights when the checkpoint carries them (the official
trainer saves both). category_id convention matches
tools/build_coco_results -- the dataset json carries ids 1..num_classes, so
the detector's 0-based label is exported as label + 1. Convert downstream
with tools/convert_coco_results.py, then evaluate with
eval_hard.py --pred-json (identical Hard protocol as the YOLO arm).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())  # official repo root on sys.path

from src.core import YAMLConfig  # noqa: E402
from src.misc import dist  # noqa: E402
from src.solver import TASKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dist.init_distributed()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    use_ema = "ema" in ckpt
    del ckpt
    # BaseSolver.__init__ only stores cfg; model/ema/postprocessor are created
    # by setup(), which train()/eval() call. Go through eval() -- the official
    # validation path: it builds the val loader and, because cfg.resume is set,
    # runs solver.resume() -> load_state_dict() picks up the EMA weights when
    # the checkpoint carries them, else the raw model. (Job 25109 died touching
    # solver.ema on a solver that had never been set up.)
    cfg = YAMLConfig(args.config, resume=args.checkpoint)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()

    # same substitution as the official solver.val(): EMA shadow weights win
    model = solver.ema.module if (use_ema and solver.ema is not None) else solver.model
    print(f"[rtdetr_export] using {'EMA' if model is not solver.model else 'raw model'} weights")
    model.eval().to(args.device)
    postprocessor = solver.postprocessor.to(args.device)

    results = []
    n_imgs = 0
    for inputs, targets in solver.val_dataloader:
        # the val loader yields an already-batched tensor; the official
        # det_engine.evaluate() does this same plain .to(device). (Job 25115
        # died in torch.stack() here: the input was a Tensor, not a list.)
        inputs = inputs.to(args.device)
        orig_sizes = torch.stack([t["orig_size"] for t in targets]).to(args.device)
        with torch.no_grad():
            outputs = model(inputs)
        outs = postprocessor(outputs, orig_sizes)
        for t, r in zip(targets, outs):
            image_id = int(t["image_id"])
            n_imgs += 1
            for label, box, score in zip(r["labels"], r["boxes"], r["scores"]):
                x1, y1, x2, y2 = [float(v) for v in box]
                results.append({
                    "image_id": image_id,
                    "category_id": int(label) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score),
                })

    with open(args.out, "w") as f:
        json.dump(results, f)
    print(f"[rtdetr_export] {n_imgs} images, {len(results)} detections -> {args.out}")


if __name__ == "__main__":
    main()
