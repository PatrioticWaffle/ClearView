"""Pretrained censor detectors: YOLOv8/11 segmentation models exported to ONNX.

Decodes the two standard Ultralytics segmentation outputs without the ``ultralytics`` package:

* ``output0``: ``(1, 4 + num_classes + 32, anchors)``, box centre/size, class scores, mask coefficients
* ``output1``: ``(1, 32, H/4, W/4)``, mask prototypes

Backends (files live in ``checkpoints/detectors``, fetched by ``scripts/download_models.py``):

* ``kitsumed``: 2D/anime "Censor Bar" and "Pixelation" (kitsumed/yolov11m_seg-2d-censorship-detection)
* ``lada`` / ``lada-fast``: mosaics in live-action footage (ladaapp/lada v4). Its ``mosaic_sfw_head``
  class (mosaics over faces) is ignored: those are not censorship to undo.

Both upstream models are AGPL-3.0.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DETECTOR_DIR = Path(__file__).resolve().parents[3] / "checkpoints" / "detectors"


@dataclass(frozen=True)
class DetectorBackend:
    filename: str
    classes: frozenset[str] | None  # class names to keep; None keeps every class


BACKENDS: dict[str, DetectorBackend] = {
    "kitsumed": DetectorBackend("kitsumed_2d_censor_seg_fp16.onnx", None),
    "lada": DetectorBackend("lada_mosaic_detection_model_v4_accurate.onnx", frozenset({"mosaic_nsfw"})),
    "lada-fast": DetectorBackend("lada_mosaic_detection_model_v4_fast.onnx", frozenset({"mosaic_nsfw"})),
}


def letterbox(img_rgb: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Fit img into a size x size gray canvas the way Ultralytics does. Returns (canvas, ratio, top, left)."""
    h, w = img_rgb.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, top, left


def decode_yolo_seg(
    pred: np.ndarray,
    proto: np.ndarray,
    image_hw: tuple[int, int],
    ratio: float,
    top: int,
    left: int,
    size: int,
    keep_classes: np.ndarray | None,
    conf: float,
    iou: float = 0.5,
) -> tuple[np.ndarray, list[tuple[int, float, list[int]]]]:
    """Turn raw YOLO-seg outputs into a [0, 1] probability map of image_hw and a list of detections.

    Each instance's mask is clipped to its box, as Ultralytics does; overlapping instances take the max.
    Detections are (class_id, score, [x1, y1, x2, y2]) in image pixels.
    """
    h, w = image_hw
    pred = pred[0].T.astype(np.float32)  # (anchors, 4 + nc + nm)
    proto = proto[0].astype(np.float32)  # (nm, mh, mw)
    nm = proto.shape[0]
    nc = pred.shape[1] - 4 - nm
    scores_all = pred[:, 4:4 + nc]
    cls = scores_all.argmax(1)
    score = scores_all.max(1)
    sel = (score >= conf) & np.isfinite(pred).all(1)
    if keep_classes is not None:
        sel &= np.isin(cls, keep_classes)
    pred, cls, score = pred[sel], cls[sel], score[sel]

    prob = np.zeros((h, w), np.float32)
    dets: list[tuple[int, float, list[int]]] = []
    if not len(pred):
        return prob, dets

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    keep = cv2.dnn.NMSBoxes(
        [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
        score.tolist(), 0.0, iou,
    )
    keep = np.array(keep, dtype=int).reshape(-1)

    _, mh, mw = proto.shape
    nh, nw = round(h * ratio), round(w * ratio)
    for k in keep:
        logits = np.nan_to_num(pred[k, 4 + nc:] @ proto.reshape(nm, -1), nan=-50.0).clip(-50.0, 50.0)
        m = 1.0 / (1.0 + np.exp(-logits.reshape(mh, mw)))
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = boxes[k].clip(0, size).astype(int)
        clipped = np.zeros_like(m)
        clipped[y1:y2, x1:x2] = m[y1:y2, x1:x2]
        clipped = cv2.resize(clipped[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)
        np.maximum(prob, clipped, out=prob)
        box = ((boxes[k] - [left, top, left, top]) / ratio).round().astype(int).tolist()
        dets.append((int(cls[k]), float(score[k]), box))
    return prob, dets


class YoloSegDetector:
    """ONNX Runtime wrapper around one censor-detection backend."""

    def __init__(
        self,
        backend: str,
        onnx_path: str | Path | None = None,
        conf: float = 0.35,
        use_gpu: bool = False,
    ) -> None:
        try:  # imported lazily: only needed when a pretrained detector is selected
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "The pretrained censor detectors need ONNX Runtime. scripts/setup.sh installs it with the "
                "native app; without that, run: pip install onnxruntime"
            ) from exc

        if backend not in BACKENDS:
            raise ValueError(f"Unknown detector {backend!r}; choose from {', '.join(BACKENDS)}")
        spec = BACKENDS[backend]
        path = Path(onnx_path) if onnx_path else DETECTOR_DIR / spec.filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Detector model not found: {path}. Download it with: "
                f"python scripts/download_models.py --only {backend}-detector"
            )
        providers = ["CPUExecutionProvider"]
        # ONNX Runtime's ROCm provider is deliberately not used: on an RX 7800 XT (ORT 1.22) it returned
        # wrong outputs for all three detectors (missed mosaics, masks on clean frames). The CPU is
        # fast enough here: 30-380 ms per frame depending on the model.
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", *providers]
        self.session = ort.InferenceSession(str(path), providers=providers)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names: dict[int, str] = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.size = int(ast.literal_eval(meta.get("imgsz", "[640, 640]"))[0])
        self.input = self.session.get_inputs()[0]
        self.half = self.input.type == "tensor(float16)"
        self.conf = conf
        if spec.classes is None:
            self.keep_classes = None
        else:
            ids = [i for i, n in self.names.items() if n in spec.classes]
            if not ids:
                raise ValueError(f"{path.name} has none of the classes {sorted(spec.classes)}: {self.names}")
            self.keep_classes = np.array(ids)

    def detect(self, img_rgb: np.ndarray) -> tuple[np.ndarray, list[tuple[int, float, list[int]]]]:
        canvas, r, top, left = letterbox(img_rgb, self.size)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        if self.half:
            x = x.astype(np.float16)
        pred, proto = self.session.run(None, {self.input.name: x})[:2]
        return decode_yolo_seg(
            pred, proto, img_rgb.shape[:2], r, top, left, self.size, self.keep_classes, self.conf
        )
