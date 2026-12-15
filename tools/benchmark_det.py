"""Latency/params/GFLOPs benchmark for the non-YOLO comparison arm.

Uses the EXACT measurement recipe of tools/model_stats.py so the paper's
efficiency table is internally consistent:

* batch=1 fp32 forward on 640x640 zeros, warmup 20 + timed 100 iterations,
  torch.cuda.synchronize() around the timed loop -> ms/img, FPS = 1000/ms
* params: every trainable tensor of the inference model

Runs inside the det_cmp environment (no ultralytics dependency):
    # mmdetection arm (run from the rcr_yolo repo root):
    python tools/benchmark_det.py --framework mmdet \
        --config cfg/det/faster_rcnn_r50_fpn_indoor.py \
        --checkpoint runs/det/frcnn-s0/best_coco_bbox_mAP_epoch_XXX.pth

    # RT-DETR arm (run from RT-DETR/rtdetr_pytorch):
    python <rcr_repo>/tools/benchmark_det.py --framework rtdetr \
        --config configs/rtdetr/rtdetr_r18vd_indoor.yml \
        --checkpoint <workdir>/last.pth --out rtdetr_bench.csv
"""
import argparse
import csv
import time
from pathlib import Path

import torch


def normalize_device(device):
    d = str(device).strip()
    if d.isdigit():
        d = f"cuda:{d}"
    try:
        dev = torch.device(d)
    except Exception:
        dev = torch.device("cpu")
    if dev.type == "cuda" and not torch.cuda.is_available():
        print("  warning: CUDA unavailable; latency skipped (login node?)")
        dev = torch.device("cpu")
    return dev


def device_name(dev):
    try:
        if dev.type == "cuda":
            return torch.cuda.get_device_name(dev)
    except Exception:
        pass
    return "cpu"


def measure_latency(forward, device, n=100, warmup=20):
    """batch=1 fp32 forward latency in ms/img (model_stats.py recipe)."""
    is_cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            forward()
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            forward()
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return dt / n * 1000.0


def count_gflops(forward, model, imgsz):
    try:
        import thop
        dummy = torch.zeros(1, 3, imgsz, imgsz,
                            device=next(model.parameters()).device)
        macs, _ = thop.profile(model, inputs=[dummy], verbose=False)
        return round(float(macs) * 2 / 1e9, 2)
    except Exception as e:
        print(f"  warning: GFLOPs unavailable ({e}); pip install thop")
        return float("nan")


def load_mmdet(config, checkpoint, device_str, imgsz):
    from mmdet.apis import init_detector
    model = init_detector(config, checkpoint, device=device_str)
    model.eval()

    def forward():
        model(torch.zeros(1, 3, imgsz, imgsz, device=device_str),
              mode="tensor")

    return model, forward


def load_rtdetr(config, checkpoint, device_str, imgsz):
    import os
    import sys
    sys.path.insert(0, os.getcwd())  # official repo root
    from src.core import YAMLConfig
    from src.solver import TASKS

    cfg = YAMLConfig(config, resume=checkpoint)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    ckpt = torch.load(checkpoint, map_location="cpu")
    use_ema = "ema" in ckpt
    del ckpt
    # BaseSolver.__init__ only stores cfg; eval() runs setup() (creates model /
    # ema) and, with cfg.resume set, loads the weights -- same path as
    # cfg/det/rtdetr_export.py, so the benchmarked weights are the evaluated ones.
    solver.eval()
    if use_ema and solver.ema is not None:
        model = solver.ema.module
    else:
        model = solver.model
    model.eval().to(device_str)

    def forward():
        model(torch.zeros(1, 3, imgsz, imgsz, device=device_str))

    return model, forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=["mmdet", "rtdetr"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=None, help="CSV output path")
    args = ap.parse_args()

    dev = normalize_device(args.device)
    dev_str = str(dev)
    if dev.type != "cuda":
        print("ERROR: paper latency numbers require a GPU node "
              "(sbatch slurm/model_stats.sh style). Aborting on CPU.")
        raise SystemExit(1)
    print(f"device={device_name(dev)} ({dev_str}) imgsz={args.imgsz} fp32 batch=1")

    loader = {"mmdet": load_mmdet, "rtdetr": load_rtdetr}[args.framework]
    model, forward = loader(args.config, args.checkpoint, dev_str, args.imgsz)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    lat = measure_latency(forward, dev, n=args.n)
    fps = 1000.0 / lat if lat > 0 else float("nan")
    gf = count_gflops(forward, model, args.imgsz)

    name = args.name or Path(args.checkpoint).parent.name
    print(f"{name:20s} params={params_m:.3f}M GFLOPs={gf} "
          f"latency={lat:.2f}ms FPS={fps:.0f}")
    print("\n| model | params (M) | GFLOPs | latency (ms) | FPS |")
    print("|---|---:|---:|---:|---:|")
    print(f"| {name} | {params_m:.3f} | {gf} | {lat:.2f} | {fps:.0f} |")

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "params_M", "gflops", "latency_ms", "fps",
                        "device", "imgsz"])
            w.writerow([name, round(params_m, 3), gf, round(lat, 2),
                        round(fps), device_name(dev), args.imgsz])
        print(f"CSV written: {args.out}")


if __name__ == "__main__":
    main()
