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
Resume (the official engine writes a rolling checkpoint.pth into --output-dir
plus numbered checkpoint{epoch:04}.pth copies):
    ... --resume /abs/path/runs_det/rtdetr-s0/checkpoint.pth
Set MAX_EPOCHS=1 for a one-epoch smoke run; otherwise keep the YAML schedule.
"""
import argparse
import faulthandler
import os
import random
import sys

import numpy as np
import torch
import torch.utils.data as _torch_data

# Cluster fix: the recurring "RuntimeError: received 0 items of ancdata" strikes
# at epoch-boundary worker respawns (jobs 23870/23965, every ~7-8 epochs). The
# 'file_system' sharing strategy was tried first and is NOT viable here: this
# node's /dev/shm is 64MB, so workers die instantly on ENOSPC (job 24031 burned
# all retries before the first iteration). Instead: persistent workers -- fork
# once at the first epoch, never respawn. (Differential evidence: the mmdet
# frcnn arm sets persistent_workers=True and ran 131 epochs with zero loader
# faults.) RT-DETR's yaml-driven create() drops keyword-only DataLoader
# kwargs, so default it here instead.
_orig_dl_init = _torch_data.DataLoader.__init__


def _persistent_dl_init(self, *args, **kwargs):
    if kwargs.get("num_workers", 0) and "persistent_workers" not in kwargs:
        kwargs["persistent_workers"] = True
    _orig_dl_init(self, *args, **kwargs)


_torch_data.DataLoader.__init__ = _persistent_dl_init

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

    # Diagnostic controls are opt-in and do not change the model or optimizer.
    if "TORCH_NUM_THREADS" in os.environ:
        threads = int(os.environ["TORCH_NUM_THREADS"])
        if threads < 1:
            ap.error("TORCH_NUM_THREADS must be positive")
        torch.set_num_threads(threads)
    trace_timeout = int(os.environ.get("TRACE_TIMEOUT", "0"))
    if trace_timeout < 0:
        ap.error("TRACE_TIMEOUT must be non-negative")
    if trace_timeout:
        faulthandler.enable()
        faulthandler.dump_traceback_later(trace_timeout, repeat=True)
        print(f"[rtdetr_train] diagnostic traceback every {trace_timeout}s",
              flush=True)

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
    if "LOG_STEP" in os.environ:
        log_step = int(os.environ["LOG_STEP"])
        if log_step < 1:
            ap.error("LOG_STEP must be positive")
        kwargs["log_step"] = log_step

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
    if "WORKERS" in os.environ:
        workers = int(os.environ["WORKERS"])
        if workers < 0:
            ap.error("WORKERS must be non-negative")
        for split in ("train", "val"):
            cfg.yaml_cfg[f"{split}_dataloader"]["num_workers"] = workers
    print(f"[rtdetr_train] epoches={cfg.yaml_cfg['epoches']}", flush=True)
    print(f"[rtdetr_train] torch threads={torch.get_num_threads()} "
          f"log_step={cfg.log_step}", flush=True)
    for split in ("train", "val"):
        loader = cfg.yaml_cfg[f"{split}_dataloader"]
        print(f"[rtdetr_train] {split}: batch={loader['batch_size']} "
              f"workers={loader['num_workers']} "
              f"annotations={loader['dataset']['ann_file']}", flush=True)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    try:
        solver.fit()
    finally:
        if trace_timeout:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
