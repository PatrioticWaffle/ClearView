"""Smoke tests for config, tiling math, pre/post filters, temporal/interpolation, queue, and models."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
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
    def test_load_configs(self) -> None:
        from media_restorer.config import load_config

        cfg = load_config(ROOT / "configs" / "ryzen_780m_laptop.yaml")
        self.assertEqual(cfg.degradation.domain, "hybrid")
        self.assertTrue(cfg.runtime.offline_only)
        self.assertTrue(cfg.temporal.scene_detection)
        self.assertTrue(cfg.video.crash_recovery)
        self.assertEqual(cfg.postprocess.color_fix, "wavelet")

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2, "numpy/opencv not installed")
    def test_pre_post_temporal_and_degradations(self) -> None:
        import numpy as np
        from media_restorer.config import (
            DegradationConfig,
            InterpolationConfig,
            PostprocessConfig,
            PreprocessConfig,
            TemporalConfig,
        )
        from media_restorer.data.degradations import synthesize_occlusion_sample, synthesize_sr_pair
        from media_restorer.pipeline.postprocessing import postprocess_frame
        from media_restorer.pipeline.preprocessing import preprocess_frame
        from media_restorer.pipeline.video_temporal import FrameInterpolator, TemporalConsistencyLocker
        from media_restorer.utils.image_ops import compute_tile_coords, temporal_smooth_masks

        coords = compute_tile_coords(length=1000, tile_size=512, overlap=32)
        self.assertEqual(coords[0][0], 0)
        self.assertEqual(coords[-1][1], 1000)

        clean = np.full((128, 128, 3), 128, dtype=np.uint8)
        sample = synthesize_occlusion_sample(clean, DegradationConfig(patch_size=128))
        self.assertEqual(sample.degraded_rgb.shape, (128, 128, 3))

        lr, hr = synthesize_sr_pair(clean, scale=4, cfg=DegradationConfig())
        self.assertEqual(lr.shape, (32, 32, 3))
        self.assertEqual(hr.shape, (128, 128, 3))

        pre = preprocess_frame(clean, PreprocessConfig(deinterlace=True, deartifact_strength=0.4))
        self.assertEqual(pre.shape, clean.shape)

        post = postprocess_frame(pre, clean, PostprocessConfig(color_fix="wavelet", grain_strength=0.05), frame_seed=1)
        self.assertEqual(post.shape, clean.shape)

        post_r = postprocess_frame(pre, clean, PostprocessConfig(color_fix="reinhard", grain_strength=0.0))
        self.assertEqual(post_r.shape, clean.shape)

        locker = TemporalConsistencyLocker(TemporalConfig(temporal_lock=True, temporal_blend=0.35))
        f0 = locker.apply(clean, post)
        f1 = locker.apply(clean, post)
        self.assertEqual(f0.shape, clean.shape)
        self.assertEqual(f1.shape, clean.shape)

        interp = FrameInterpolator(InterpolationConfig(enabled=True, multiplier=2, backend="flow"))
        expanded = interp.expand_sequence([clean, post])
        self.assertEqual(len(expanded), 3)

        m0 = np.zeros((32, 32), dtype=np.uint8)
        m1 = np.zeros((32, 32), dtype=np.uint8)
        m1[10:20, 10:20] = 255
        smoothed = temporal_smooth_masks([m0, m1, m0], window=3)
        self.assertEqual(smoothed[0][15, 15], 255)

    @unittest.skipUnless(HAS_NUMPY and HAS_CV2 and HAS_TORCH, "full ml deps not installed")
    def test_queue_persistence(self) -> None:
        from media_restorer.pipeline.queue_manager import BatchQueueManager

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            img = t / "a.png"
            img.write_bytes(b"placeholder")
            mgr = BatchQueueManager(t / "queue.json")
            self.assertEqual(mgr.add_path(img, t / "out"), 1)
            reloaded = BatchQueueManager(t / "queue.json")
            self.assertEqual(len(reloaded.jobs), 1)
            self.assertEqual(reloaded.jobs[0].status, "pending")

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
        self.assertTrue(torch.isfinite(SegmentationLoss()(logits, mask)))

        for onnx_safe in (False, True):
            inp = FFCInpainter(base_channels=16, num_ffc_blocks=2, onnx_safe=onnx_safe)
            restored = inp(x, mask, preserve_mosaic_hint=True)
            self.assertEqual(restored.shape, (1, 3, 64, 64))

        up = CompactSPANUpscaler(scale=4, num_channels=16, num_blocks=2)
        self.assertEqual(up(x).shape, (1, 3, 256, 256))
        self.assertEqual(PatchGANDiscriminator(in_channels=3, base_channels=16)(x).ndim, 4)


if __name__ == "__main__":
    unittest.main()
