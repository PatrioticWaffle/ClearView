"""big-LaMa inpainter: key mapping always; real inference when checkpoints/big-lama.safetensors exists."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in ("torch", "spandrel", "safetensors", "cv2", "yaml"))
LAMA = ROOT / "checkpoints" / "big-lama.safetensors"


@unittest.skipUnless(HAS_DEPS, "torch/spandrel/safetensors/opencv not installed")
class TestLama(unittest.TestCase):
    def test_generator_prefix_is_mapped_for_spandrel(self) -> None:
        import torch

        from media_restorer.models.lama import _rename_keys

        out = _rename_keys({"generator.model.1.ffc.convl2l.weight": torch.zeros(1), "other": torch.zeros(1)})
        self.assertEqual(set(out), {"model.model.1.ffc.convl2l.weight", "other"})

    def test_missing_weights_gives_clear_error(self) -> None:
        import torch

        from media_restorer.config import InpainterConfig
        from media_restorer.pipeline.stages import InpainterStage

        stage = InpainterStage(InpainterConfig(backend="lama"), torch.device("cpu"), torch.float32)
        with self.assertRaisesRegex(ValueError, "lama_weights"):
            stage.load()

    def test_onnx_safe_irfftn_matches_torch(self) -> None:
        import torch

        from media_restorer.models.lama import onnx_safe_irfftn

        for h, w in ((32, 32), (40, 56), (33, 45)):
            x = torch.randn(2, 4, h, w)
            spec = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
            ref = torch.fft.irfftn(spec, s=(h, w), dim=(-2, -1), norm="ortho")
            got = onnx_safe_irfftn(spec, s=(h, w), dim=(-2, -1), norm="ortho")
            self.assertLess(float((ref - got).abs().max()), 1e-5, (h, w))

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime") is not None, "onnxruntime not installed")
    def test_fft_round_trip_exports_and_runs_in_onnxruntime(self) -> None:
        # Guards the ONNX Runtime 1.22 incompatibility: a plain irfftn export fails to load there.
        import tempfile

        import numpy as np
        import onnxruntime as ort
        import torch

        from media_restorer.models.lama import onnx_safe_irfftn

        class RoundTrip(torch.nn.Module):
            def forward(self, x):
                spec = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
                return onnx_safe_irfftn(spec, s=x.shape[-2:], dim=(-2, -1), norm="ortho")

        h = 16 * torch.export.Dim("h16", min=4, max=128)
        w = 16 * torch.export.Dim("w16", min=4, max=128)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fft.onnx"
            torch.onnx.export(
                RoundTrip().eval(), (torch.rand(1, 4, 64, 64),), str(path),
                dynamic_shapes=({2: h, 3: w},), opset_version=18, dynamo=True, verbose=False,
            )
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            x = np.random.rand(1, 4, 96, 128).astype(np.float32)  # a different size than exported with
            out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        self.assertLess(float(np.abs(out - x).max()), 1e-4)

    @unittest.skipUnless(LAMA.is_file(), "big-lama.safetensors not downloaded")
    def test_fills_hole_in_smooth_image_and_keeps_the_rest(self) -> None:
        import numpy as np
        import torch

        from media_restorer.config import InpainterConfig
        from media_restorer.pipeline.stages import InpainterStage

        # Smooth diagonal gradient with a hole cut in the middle.
        yy, xx = np.mgrid[0:192, 0:256].astype(np.float32)
        img = np.stack([xx / 256 * 255, yy / 192 * 255, np.full_like(xx, 120)], axis=-1).astype(np.uint8)
        mask = np.zeros((192, 256), np.uint8)
        mask[70:120, 100:160] = 255
        holed = img.copy()
        holed[mask > 0] = 0

        cfg = InpainterConfig(backend="lama", lama_weights=str(LAMA), roi_size=256, roi_pad=48, feather_px=0)
        with InpainterStage(cfg, torch.device("cpu"), torch.float32) as stage:
            out = stage.inpaint_frame(holed, mask)

        self.assertEqual(out.shape, img.shape)
        # Away from the hole the frame is untouched.
        np.testing.assert_array_equal(out[:40], holed[:40])
        # Inside the hole LaMa continues the gradient instead of leaving black.
        err = np.abs(out[mask > 0].astype(np.float32) - img[mask > 0].astype(np.float32)).mean()
        self.assertLess(err, 20.0, f"mean abs error inside hole: {err:.1f}")


if __name__ == "__main__":
    unittest.main()
