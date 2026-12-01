"""Thin training wrapper around the official RT-DETR repo (run FROM the repo root).

Why not tools/train.py: the official CLI has no --seed / --output-dir flags,
and the non-YOLO comparison arm needs per-seed work dirs for the slurm array
jobs. YAMLConfig(cfg_path, **kwargs) merges kwargs into the yaml dict, so we
pass output_dir through there and seed the RNGs ourselves before the solver
is constructed (module import order of the official repo is preserved).

Usage (det_rtdet env, cwd = RT-DETR/rtdetr_pytorch):
    python <this_repo>/cfg/det/rtdetr_train.py \
        --config configs/rtdetr/rtdetr_r18vd_indoor.yml \
        --seed 0 --output-dir /abs/path/runs_det/rtdetr-s0 --use-amp
Resume (the official engine writes last.pth into --output-dir):
    ... --resume /abs/path/runs_det/rtdetr-s0/last.pth
Set MAX_EPOCHS=1 for a one-epoch smoke run; otherwise keep the YAML schedule.
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())  # official repo root on sys.path

from src.core import YAMLConfig  # noqa: E402
from src.misc import dist  # noqa: E402
from src.solver import TASKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=None,
                    help="override the yaml output_dir (per-seed work dir)")
    ap.add_argument("--resume", default="")
    ap.add_argument("--use-amp", action="store_true")
    args = ap.parse_args()

    dist.init_distributed()

    kwargs = {}
    if "MAX_EPOCHS" in os.environ:
        max_epochs = int(os.environ["MAX_EPOCHS"])
        if max_epochs < 1:
            ap.error("MAX_EPOCHS must be positive")
        kwargs["epoches"] = max_epochs  # spelling used by the official repo
    if args.output_dir:
        kwargs["output_dir"] = args.output_dir
    if args.use_amp:
        kwargs["use_amp"] = True

    # seed before the solver builds dataloaders / initializes weights
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(f"[rtdetr_train] seed={args.seed} output_dir={args.output_dir}")

    cfg = YAMLConfig(args.config, resume=args.resume, **kwargs)
    required = ("task", "model", "criterion", "postprocessor",
                "train_dataloader", "val_dataloader")
    missing = [key for key in required if key not in cfg.yaml_cfg]
    if missing:
        raise ValueError(
            f"{args.config}: missing {missing}; RT-DETR inheritance uses "
            "'__include__', not 'include'")
    if cfg.yaml_cfg["task"] not in TASKS:
        raise ValueError(f"Unknown task {cfg.yaml_cfg['task']!r}; expected {list(TASKS)}")
    print(f"[rtdetr_train] epoches={cfg.yaml_cfg['epoches']}", flush=True)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.fit()


if __name__ == "__main__":
    main()
