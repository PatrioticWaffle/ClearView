"""Regression tests for the color-fix mosaic leak and interpolation frame counting."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
HAS_PIPELINE_DEPS = HAS_CV2 and HAS_TORCH and HAS_YAML

FILL = (200, 120, 90)  # color the fake inpainter paints into masked regions


def _mosaic_image(size: int = 64, block: int = 8):
    """Gray-gradient image whose center 32x32 is a high-contrast checker mosaic."""
    import numpy as np

    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[..., 0] = np.linspace(40, 160, size, dtype=np.uint8)[None, :]
    img[..., 1] = 100
    img[..., 2] = np.linspace(160, 40, size, dtype=np.uint8)[:, None]
    lo, hi = size // 4, size * 3 // 4
    for y in range(lo, hi, block):
        for x in range(lo, hi, block):
            val = 255 if ((x // block) + (y // block)) % 2 == 0 else 0
            img[y : y + block, x : x + block] = val
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[lo:hi, lo:hi] = 255
    return img, mask


class _FakeInpainter:
    """Stand-in for InpainterStage that fills masked pixels with a flat color."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass

    def inpaint_frame(self, frame_rgb, mask_u8):
        out = frame_rgb.copy()
        out[mask_u8 > 0] = FILL
        return out


@unittest.skipUnless(HAS_PIPELINE_DEPS, "numpy/opencv/torch/yaml not installed")
class TestColorFixDoesNotRestoreMosaic(unittest.TestCase):
    def _run_image_pipeline(self, color_fix: str):
        import cv2

        from media_restorer.config import AppConfig
        from media_restorer.pipeline import image_pipeline

        img, mask = _mosaic_image()
        cfg = AppConfig()
        cfg.runtime.device = "cpu"
        cfg.segmenter.enabled = False
        cfg.inpainter.enabled = True
        cfg.upscaler.enabled = True  # untrained CompactSPAN == clean bicubic 4x
        cfg.upscaler.scale = 4
        cfg.upscaler.tile_size = 128
        cfg.postprocess.color_fix = color_fix

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cv2.imwrite(str(t / "in.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(t / "mask.png"), mask)
            with mock.patch.object(image_pipeline, "InpainterStage", _FakeInpainter):
                out = image_pipeline.process_image_or_folder(
                    t / "in.png", t / "out.png", cfg, external_mask=t / "mask.png"
                )
            result = cv2.cvtColor(cv2.imread(str(out[0])), cv2.COLOR_BGR2RGB)
        return result

    def _assert_masked_region_is_fill(self, result) -> None:
        import numpy as np

        # Inner part of the (4x upscaled) masked square, away from the blended border.
        inner = result[96:160, 96:160].astype(np.float32)
        mean = inner.reshape(-1, 3).mean(axis=0)
        # Mosaic blocks are 0/255 checkers; if they leak back the region's spread becomes huge.
        self.assertLess(float(inner.std(axis=(0, 1)).max()), 12.0, f"mosaic leaked back (mean={mean})")
        np.testing.assert_allclose(mean, FILL, atol=15.0)

    def test_wavelet_color_fix_keeps_inpainted_region(self) -> None:
        self._assert_masked_region_is_fill(self._run_image_pipeline("wavelet"))

    def test_reinhard_color_fix_keeps_inpainted_region(self) -> None:
        self._assert_masked_region_is_fill(self._run_image_pipeline("reinhard"))


@unittest.skipUnless(HAS_CV2 and HAS_TORCH and HAS_YAML, "numpy/opencv/torch/yaml not installed")
class TestInterpolationFrameCount(unittest.TestCase):
    def test_expand_emits_exactly_mult_frames_per_input(self) -> None:
        import numpy as np

        from media_restorer.config import InterpolationConfig
        from media_restorer.pipeline.video_pipeline import expand_with_interpolation
        from media_restorer.pipeline.video_temporal import FrameInterpolator

        interp = FrameInterpolator(InterpolationConfig(enabled=True, multiplier=3, backend="flow"))
        frames = [np.full((32, 32, 3), v, dtype=np.uint8) for v in (10, 50, 90, 130)]

        # Scene start: no previous frame.
        out, tail = expand_with_interpolation(frames, None, interp, 3)
        self.assertEqual(len(out), len(frames) * 3)
        self.assertIs(tail, frames[-1])
        # The first frame is held for its leading slots, and each input frame ends its group.
        for k in range(3):
            np.testing.assert_array_equal(out[k], frames[0])
        for i, f in enumerate(frames):
            np.testing.assert_array_equal(out[i * 3 + 2], f)

        # Mid-scene continuation: previous tail present.
        out2, _ = expand_with_interpolation(frames, frames[-1], interp, 3)
        self.assertEqual(len(out2), len(frames) * 3)

        # No interpolation: passthrough.
        out3, tail3 = expand_with_interpolation(frames, None, interp, 1)
        self.assertEqual(len(out3), len(frames))
        self.assertIs(tail3, frames[-1])

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
    def test_video_output_count_and_crash_resume(self) -> None:
        from media_restorer.config import AppConfig
        from media_restorer.pipeline import video_pipeline

        n_frames, mult = 10, 2
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            src = t / "in.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                 f"testsrc=size=64x48:rate=10:duration={n_frames / 10}",
                 "-pix_fmt", "yuv420p", str(src)],
                check=True,
            )

            cfg = AppConfig()
            cfg.runtime.device = "cpu"
            cfg.segmenter.enabled = False
            cfg.inpainter.enabled = False
            cfg.upscaler.enabled = False
            cfg.temporal.scene_detection = False
            cfg.interpolation.enabled = True
            cfg.interpolation.multiplier = mult
            cfg.interpolation.backend = "flow"
            cfg.video.chunk_size = 4  # 10 frames -> chunks of 4, 4, 2
            cfg.video.crash_recovery = True
            cfg.video.keep_frame_cache = True
            cfg.video.work_dir = str(t / "cache")

            out = video_pipeline.process_video(src, t / "out.mp4", cfg)
            self.assertEqual(self._count_frames(out), n_frames * mult)

            # Second run must resume every chunk from the cache without reprocessing anything.
            with mock.patch.object(
                video_pipeline, "_process_chunk_stages", side_effect=AssertionError("chunk was reprocessed")
            ):
                out_again = video_pipeline.process_video(src, t / "out2.mp4", cfg)
            self.assertEqual(self._count_frames(out_again), n_frames * mult)

    @staticmethod
    def _count_frames(path: Path) -> int:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
            check=True, capture_output=True, text=True,
        )
        return int(json.loads(proc.stdout)["streams"][0]["nb_read_frames"])


@unittest.skipUnless(HAS_PIPELINE_DEPS, "needs cv2, torch and yaml")
class TestUpscaleSpeedPaths(unittest.TestCase):
    """The faster upscale and color-fix paths must give the same pictures as the old ones."""

    def test_device_tiling_matches_numpy_tiling(self) -> None:
        import numpy as np
        import torch

        from media_restorer.config import UpscalerConfig
        from media_restorer.pipeline.stages import UpscalerStage
        from media_restorer.utils.image_ops import run_tiled_rgb

        torch.manual_seed(0)
        cfg = UpscalerConfig(scale=2, num_channels=8, num_blocks=1, tile_size=48, tile_overlap=8)
        stage = UpscalerStage(cfg, torch.device("cpu"), torch.float32).load()
        frame = np.random.default_rng(0).integers(0, 256, (70, 101, 3), dtype=np.uint8)

        def old_tile(tile: np.ndarray) -> np.ndarray:
            t = torch.from_numpy(tile).permute(2, 0, 1)[None].float() / 255.0
            with torch.inference_mode():
                out = stage.model(t)
            return (out[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)

        old = run_tiled_rgb(frame, old_tile, scale=2, tile_size=48, overlap=8).astype(int)
        new = stage.upscale_frame(frame).astype(int)
        self.assertEqual(new.shape, (140, 202, 3))
        self.assertLessEqual(np.abs(old - new).max(), 1)  # old path rounded each tile before blending

    def test_cpu_upscaler_is_channels_last_and_unchanged(self) -> None:
        import numpy as np
        import torch

        from media_restorer.config import UpscalerConfig
        from media_restorer.pipeline.stages import UpscalerStage

        torch.manual_seed(0)
        cfg = UpscalerConfig(scale=2, num_channels=8, num_blocks=1, tile_size=48, tile_overlap=8)
        stage = UpscalerStage(cfg, torch.device("cpu"), torch.float32).load()
        weight = next(p for p in stage.model.parameters() if p.dim() == 4)
        self.assertTrue(weight.is_contiguous(memory_format=torch.channels_last))
        frame = np.random.default_rng(2).integers(0, 256, (40, 56, 3), dtype=np.uint8)
        fast = stage.upscale_frame(frame).astype(int)
        stage.model = stage.model.to(memory_format=torch.contiguous_format)
        plain = stage.upscale_frame(frame).astype(int)
        self.assertLessEqual(np.abs(fast - plain).max(), 1)

    def test_wavelet_single_pass_matches_two_pass(self) -> None:
        import cv2
        import numpy as np

        from media_restorer.pipeline.postprocessing import wavelet_color_fix

        rng = np.random.default_rng(1)
        tgt = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
        src = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)

        def low(img):
            for i in range(5):
                r = 2**i
                img = cv2.GaussianBlur(img, (2 * r + 1, 2 * r + 1), sigmaX=float(r))
            return img

        s = cv2.resize(src, (128, 96), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        t = tgt.astype(np.float32)
        two_pass = np.clip(t - low(t) + low(s), 0, 255).astype(np.uint8).astype(int)
        self.assertLessEqual(np.abs(wavelet_color_fix(tgt, src).astype(int) - two_pass).max(), 1)


if __name__ == "__main__":
    unittest.main()
