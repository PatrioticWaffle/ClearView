"""Tests for the pretrained YOLO-seg censor detector decoding and wiring (no model files needed)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in ("cv2", "numpy", "torch", "yaml"))


def _fake_outputs(boxes, class_scores, size=64, nm=4):
    """Build YOLO-seg outputs: each anchor's mask is prototype 0 (all +10 logits) via coefficient 1."""
    import numpy as np

    n, nc = len(boxes), len(class_scores[0])
    pred = np.zeros((1, 4 + nc + nm, n), np.float32)
    for i, ((cx, cy, w, h), scores) in enumerate(zip(boxes, class_scores)):
        pred[0, :4, i] = (cx, cy, w, h)
        pred[0, 4:4 + nc, i] = scores
        pred[0, 4 + nc, i] = 1.0
    proto = np.zeros((1, nm, size // 4, size // 4), np.float32)
    proto[0, 0] = 10.0
    return pred, proto


@unittest.skipUnless(HAS_DEPS, "needs cv2, numpy, torch and yaml")
class TestDecodeYoloSeg(unittest.TestCase):
    def test_mask_is_clipped_to_box_and_mapped_back_through_letterbox(self) -> None:
        from media_restorer.models.yolo_detector import decode_yolo_seg

        # A 64x32 image letterboxed into 64x64: ratio 1, 16 px of padding above and below.
        pred, proto = _fake_outputs([(32, 32, 16, 16)], [[0.9, 0.1]])
        prob, dets = decode_yolo_seg(pred, proto, (32, 64), 1.0, 16, 0, 64, None, conf=0.35)
        self.assertEqual(prob.shape, (32, 64))
        self.assertEqual(dets, [(0, dets[0][1], [24, 8, 40, 24])])
        self.assertAlmostEqual(dets[0][1], 0.9, places=5)
        inside = prob[10:22, 26:38]
        self.assertGreater(inside.min(), 0.99)
        self.assertEqual(prob[:, :20].max(), 0.0)  # outside the box: clipped away
        self.assertEqual(prob[:, 44:].max(), 0.0)

    def test_confidence_and_class_filters(self) -> None:
        import numpy as np

        from media_restorer.models.yolo_detector import decode_yolo_seg

        pred, proto = _fake_outputs([(16, 16, 8, 8), (48, 48, 8, 8)], [[0.2, 0.0], [0.0, 0.8]])
        _, dets = decode_yolo_seg(pred, proto, (64, 64), 1.0, 0, 0, 64, None, conf=0.35)
        self.assertEqual([d[0] for d in dets], [1])  # first anchor is under the threshold
        _, dets = decode_yolo_seg(pred, proto, (64, 64), 1.0, 0, 0, 64, np.array([0]), conf=0.1)
        self.assertEqual([d[0] for d in dets], [0])  # class 1 filtered out (e.g. Lada's face mosaics)

    def test_non_finite_outputs_are_ignored(self) -> None:
        import numpy as np

        from media_restorer.models.yolo_detector import decode_yolo_seg

        pred, proto = _fake_outputs([(32, 32, 16, 16)], [[0.9]])
        pred[0, 0, 0] = np.nan
        prob, dets = decode_yolo_seg(pred, proto, (64, 64), 1.0, 0, 0, 64, None, conf=0.35)
        self.assertEqual(dets, [])
        self.assertEqual(prob.max(), 0.0)


@unittest.skipUnless(HAS_DEPS, "needs cv2, numpy, torch and yaml")
class TestDetectorWiring(unittest.TestCase):
    def test_missing_model_names_the_download_command(self) -> None:
        if importlib.util.find_spec("onnxruntime") is None:
            self.skipTest("needs onnxruntime")
        from media_restorer.models.yolo_detector import YoloSegDetector

        with self.assertRaisesRegex(FileNotFoundError, "--only lada-fast-detector"):
            YoloSegDetector("lada-fast", onnx_path=ROOT / "does-not-exist.onnx")

    def test_segmenter_stage_uses_the_detector_mask(self) -> None:
        import numpy as np
        import torch

        from media_restorer.config import SegmenterConfig
        from media_restorer.pipeline import stages

        prob = np.zeros((40, 60), np.float32)
        prob[10:30, 20:40] = 0.9
        fake = mock.Mock()
        fake.detect.return_value = (prob, [(0, 0.9, [20, 10, 40, 30])])
        with mock.patch.object(stages, "YoloSegDetector", return_value=fake) as ctor:
            cfg = SegmenterConfig(backend="kitsumed", dilate_px=0, min_area_px=0)
            with stages.SegmenterStage(cfg, torch.device("cpu"), torch.float32) as st:
                mask = st.predict_mask(np.zeros((40, 60, 3), np.uint8))
        ctor.assert_called_once()
        self.assertEqual(ctor.call_args.args[0], "kitsumed")
        self.assertEqual(int((mask > 0).sum()), 20 * 20)

    def test_cli_detector_flag_sets_backend(self) -> None:
        from media_restorer import cli

        seen = {}

        def fake_run(input_path, output_path, cfg, **kwargs):
            seen["backend"] = cfg.segmenter.backend
            return []

        with mock.patch.object(cli, "process_image_or_folder", side_effect=fake_run):
            cli.main(["-i", "in.png", "-o", "out", "--detector", "lada-fast"])
        self.assertEqual(seen["backend"], "lada-fast")

if __name__ == "__main__":
    unittest.main()
