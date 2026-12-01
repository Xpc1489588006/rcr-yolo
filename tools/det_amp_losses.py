"""Numerically stable MMDetection losses for mixed-precision comparison runs."""
import torch

from mmdet.models.losses.focal_loss import FocalLoss
from mmdet.registry import MODELS


@MODELS.register_module()
class FP32FocalLoss(FocalLoss):
    """Keep the stock focal loss and reduction, but execute its kernel in FP32.

    MMCV 2.1's CUDA kernel computes both log(p) and log(1-p) in the input
    dtype. With FP16, probabilities can round to 0/1 and FLT_MIN rounds to
    zero; multiplying a masked log(0) by zero then produces NaN. Casting
    logits before entering that kernel preserves AMP in the detector while
    keeping the loss and its reduction in FP32, with gradients through cast.
    """

    def forward(self, pred, target, weight=None, avg_factor=None,
                reduction_override=None):
        with torch.autocast(device_type=pred.device.type, enabled=False):
            return super().forward(
                pred.float(), target,
                weight=weight.float() if weight is not None else None,
                avg_factor=avg_factor.float() if isinstance(avg_factor, torch.Tensor)
                else avg_factor,
                reduction_override=reduction_override)
