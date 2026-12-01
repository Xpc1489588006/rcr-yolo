"""Compare AMP focal loss and gradients against the stock FP32 calculation."""
import unittest

try:
    import torch
    from mmdet.models.losses.focal_loss import FocalLoss
    from tools.det_amp_losses import FP32FocalLoss
except ImportError as exc:
    torch = None
    DEPENDENCY_ERROR = str(exc)
else:
    DEPENDENCY_ERROR = ""


@unittest.skipIf(torch is None, f"Requires det_cmp environment: {DEPENDENCY_ERROR}")
class AMPClassificationLossTest(unittest.TestCase):
    def compare(self, device):
        # Saturated positive/negative logits, ordinary logits, and a background
        # target (num_classes) exercise the CUDA kernel's masked log terms.
        values = [[-20., 20., 0.], [20., -20., 1.], [0.5, -0.5, -20.]]
        logits = torch.tensor(values, dtype=torch.float16, device=device,
                              requires_grad=True)
        reference_logits = logits.detach().float().requires_grad_(True)
        targets = torch.tensor([0, 1, 3], device=device)
        weights = torch.tensor([1., 0.5, 1.], dtype=torch.float16, device=device)
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            loss = FP32FocalLoss()(logits, targets, weight=weights, avg_factor=2)
        reference = FocalLoss()(reference_logits, targets,
                                weight=weights.float(), avg_factor=2)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())
        torch.testing.assert_close(loss, reference)
        loss.backward()
        reference.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        torch.testing.assert_close(logits.grad.float(), reference_logits.grad,
                                   atol=1e-3, rtol=1e-3)

    def test_cpu_loss_and_gradient(self):
        self.compare("cpu")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),
                         "CUDA device required")
    def test_cuda_amp_loss_and_gradient(self):
        self.compare("cuda")


if __name__ == "__main__":
    unittest.main()
