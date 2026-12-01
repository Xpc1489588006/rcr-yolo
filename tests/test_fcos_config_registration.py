"""Load the real FCOS config in a fresh process before importing its custom loss."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec("mmdet") and
                     importlib.util.find_spec("mmengine"),
                     "Requires det_cmp environment")
class FCOSConfigRegistrationTest(unittest.TestCase):
    def test_loss_resolves_without_preimport(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "fcos.py"
            config.write_text(
                (root / "cfg/det/fcos_r50_fpn_indoor.py").read_text(encoding="utf-8"),
                encoding="utf-8")
            config.with_name("base_indoor.py").write_text(
                "data_root = '/unused/'\nclasses = ('first', 'last')\n"
                "num_classes = 2\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-c", """
import sys
from mmengine.config import Config
assert 'tools.det_amp_losses' not in sys.modules
cfg = Config.fromfile(sys.argv[1])
from mmdet.registry import MODELS
loss = MODELS.build(cfg.model.bbox_head.loss_cls)
assert type(loss).__name__ == 'FP32FocalLoss'
assert MODELS.get('FP32FocalLoss') is type(loss)
print('Fresh config load and registered loss build: OK')
""", str(config)], cwd=root, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
