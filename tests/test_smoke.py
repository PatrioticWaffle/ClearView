"""Smoke tests for config, tiling math, synthetic degradations, and custom models."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

HAS_YAML = importlib.util.find_spec("yaml") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestProjectScaffold(unittest.TestCase):
    @unittest.skipUnless(HAS_YAML, "PyYAML not installed")
    def test_load_default_config(self) -> None:
        from media_restorer.config import load_config

        cfg = load_config(ROOT / "configs" / "default.yaml")
        self.assertEqual(cfg.degradation.domain, "hybrid")
        self.assertEqual(cfg.upscaler.scale, 4)
        self.assertEqual(cfg.video.chunk_size, 60)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "numpy/opencv not installed")
    def test_tile_coords_and_degradations(self) -> None:
        import numpy as np
        from media_restorer.config import DegradationConfig
        from media_restorer.data.degradations import synthesize_occlusion_sample, synthesize_sr_pair
        from media_restorer.utils.image_ops import compute_tile_coords, temporal_smooth_masks

        coords = compute_tile_coords(length=1000, tile_size=512, overlap=32)
        self.assertEqual(coords[0][0], 0)
        self.assertEqual(coords[-1][1], 1000)

        clean = np.full((256, 256, 3), 128, dtype=np.uint8)
        sample = synthesize_occlusion_sample(clean, DegradationConfig(patch_size=256))
        self.assertEqual(sample.degraded_rgb.shape, (256, 256, 3))
        self.assertEqual(sample.mask_u8.shape, (256, 256))

        lr, hr = synthesize_sr_pair(clean, scale=4, cfg=DegradationConfig())
        self.assertEqual(lr.shape, (64, 64, 3))
        self.assertEqual(hr.shape, (256, 256, 3))

        m0 = np.zeros((32, 32), dtype=np.uint8)
        m1 = np.zeros((32, 32), dtype=np.uint8)
        m1[10:20, 10:20] = 255
        smoothed = temporal_smooth_masks([m0, m1, m0], window=3)
        self.assertTrue(smoothed[0][15, 15] == 255)
        self.assertTrue(smoothed[2][15, 15] == 255)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_custom_models_forward_shapes(self) -> None:
        import torch
        from media_restorer.models.inpainter import FFCInpainter
        from media_restorer.models.losses import PatchGANDiscriminator, SegmentationLoss
        from media_restorer.models.segmenter import FrequencyAwareSegmenter
        from media_restorer.models.upscaler import CompactSPANUpscaler

        x = torch.rand(1, 3, 64, 64)
        mask = torch.zeros(1, 1, 64, 64)
        mask[:, :, 16:48, 16:48] = 1.0

        seg = FrequencyAwareSegmenter(base_channels=16)
        logits = seg(x)
        self.assertEqual(logits.shape, (1, 1, 64, 64))
        loss = SegmentationLoss()(logits, mask)
        self.assertTrue(torch.isfinite(loss))

        inp = FFCInpainter(base_channels=16, num_ffc_blocks=2)
        restored = inp(x, mask, preserve_mosaic_hint=True)
        self.assertEqual(restored.shape, (1, 3, 64, 64))

        up = CompactSPANUpscaler(scale=4, num_channels=16, num_blocks=2)
        sr = up(x)
        self.assertEqual(sr.shape, (1, 3, 256, 256))

        disc = PatchGANDiscriminator(in_channels=3, base_channels=16)
        d_out = disc(restored)
        self.assertEqual(d_out.ndim, 4)


if __name__ == "__main__":
    unittest.main()
