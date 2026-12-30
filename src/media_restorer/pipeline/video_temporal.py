"""Video scene detection, optical-flow / RIFE frame interpolation, and temporal consistency locking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from media_restorer.config import InterpolationConfig, TemporalConfig


@dataclass(frozen=True)
class SceneRange:
    start_frame: int  # inclusive
    end_frame: int    # exclusive


def detect_video_scenes(video_path: str | Path, threshold: float = 27.0) -> list[SceneRange]:
    """Detect hard scene cuts using PySceneDetect when installed, else fast HSV/luma cut detection."""
    path_str = str(video_path)

    # 1. Preferred: PySceneDetect ContentDetector
    try:
        from scenedetect import ContentDetector, detect  # type: ignore

        raw_scenes = detect(path_str, ContentDetector(threshold=threshold))
        if raw_scenes:
            return [SceneRange(s[0].get_frames(), s[1].get_frames()) for s in raw_scenes]
    except Exception:
        pass

    # 2. Zero-dependency OpenCV fallback (downscaled HSV histogram + mean absolute frame diff)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return []

    scenes: list[SceneRange] = []
    start_idx = 0
    idx = 0
    prev_hsv: np.ndarray | None = None
    prev_hist: np.ndarray | None = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if prev_hsv is not None and prev_hist is not None:
            mad = float(np.abs(hsv.astype(np.float32) - prev_hsv.astype(np.float32)).mean())
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            if (mad >= threshold and corr < 0.75) or corr < 0.35:
                if idx > start_idx:
                    scenes.append(SceneRange(start_idx, idx))
                    start_idx = idx
        prev_hsv = hsv
        prev_hist = hist
        idx += 1

    cap.release()
    if idx > start_idx:
        scenes.append(SceneRange(start_idx, idx))
    return scenes


def compute_optical_flow(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> np.ndarray:
    """Compute dense optical flow (prev -> curr) using OpenCV DIS (fast & accurate) or Farneback."""
    g0 = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)
    if hasattr(cv2, "DISOpticalFlow_create"):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return dis.calc(g0, g1, None)
    return cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def warp_image_with_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp img using backward displacement flow (dst(x, y) = src(x + fx, y + fy))."""
    h, w = img.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


class TemporalConsistencyLocker:
    """Occlusion-aware bidirectional optical-flow temporal texture lock (Ebsynth-inspired).

    Warps the previously restored frame forward into the current frame using dense optical flow,
    computes a forward-backward occlusion consistency mask, and softly blends stable pixels
    so skin pores, hair, and fabric textures do not shimmer across frames.
    Call reset() at every scene boundary to avoid smearing across hard cuts.
    """

    def __init__(self, cfg: TemporalConfig) -> None:
        self.cfg = cfg
        self._prev_orig: np.ndarray | None = None
        self._prev_restored: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_orig = None
        self._prev_restored = None

    def apply(self, curr_orig_rgb: np.ndarray, curr_restored_rgb: np.ndarray) -> np.ndarray:
        if not self.cfg.temporal_lock or self.cfg.temporal_blend <= 0.0:
            return curr_restored_rgb

        if self._prev_orig is None or self._prev_restored is None:
            self._prev_orig = curr_orig_rgb.copy()
            self._prev_restored = curr_restored_rgb.copy()
            return curr_restored_rgb

        if (
            self._prev_orig.shape != curr_orig_rgb.shape
            or self._prev_restored.shape != curr_restored_rgb.shape
        ):
            self.reset()
            return self.apply(curr_orig_rgb, curr_restored_rgb)

        # Compute bidirectional flow at moderate resolution for speed & memory safety on 16 GB RAM.
        orig_h, orig_w = curr_orig_rgb.shape[:2]
        flow_scale = min(1.0, 640.0 / max(orig_h, orig_w))
        fw = max(64, int(orig_w * flow_scale))
        fh = max(64, int(orig_h * flow_scale))
        p_small = cv2.resize(self._prev_orig, (fw, fh), interpolation=cv2.INTER_AREA)
        c_small = cv2.resize(curr_orig_rgb, (fw, fh), interpolation=cv2.INTER_AREA)

        # Backward flow (curr -> prev) for warping prev_restored into curr coordinates
        flow_c2p = compute_optical_flow(c_small, p_small)
        flow_p2c = compute_optical_flow(p_small, c_small)

        # Forward-backward consistency check detects newly disoccluded regions & fast motion.
        warped_p2c = warp_image_with_flow(flow_p2c, flow_c2p)
        fb_err = np.linalg.norm(flow_c2p + warped_p2c, axis=2)
        confidence = np.exp(-((fb_err / max(0.5, self.cfg.flow_occlusion_thresh)) ** 2)).astype(np.float32)

        # Scale flow and confidence to restored output resolution.
        rh, rw = curr_restored_rgb.shape[:2]
        sx, sy = rw / float(fw), rh / float(fh)
        flow_hi = cv2.resize(flow_c2p, (rw, rh), interpolation=cv2.INTER_LINEAR)
        flow_hi[..., 0] *= sx
        flow_hi[..., 1] *= sy
        conf_hi = cv2.resize(confidence, (rw, rh), interpolation=cv2.INTER_LINEAR)[..., None]

        warped_prev = warp_image_with_flow(self._prev_restored, flow_hi)
        alpha = np.clip(self.cfg.temporal_blend * conf_hi, 0.0, 0.85)
        locked = warped_prev.astype(np.float32) * alpha + curr_restored_rgb.astype(np.float32) * (1.0 - alpha)
        out = np.clip(locked, 0.0, 255.0).astype(np.uint8)

        self._prev_orig = curr_orig_rgb.copy()
        self._prev_restored = out.copy()
        return out


class FrameInterpolator:
    """Boost video FPS (e.g. 24->48/60fps) via RIFE weights (if provided) or bidirectional optical flow."""

    def __init__(self, cfg: InterpolationConfig) -> None:
        self.cfg = cfg
        self._rife_session = None
        if cfg.enabled and cfg.rife_weights and cfg.backend in ("auto", "rife"):
            self._try_load_rife(cfg.rife_weights)

    def _try_load_rife(self, weights_path: str) -> None:
        path = Path(weights_path)
        if not path.exists():
            return
        if path.suffix.lower() == ".onnx":
            try:
                import onnxruntime as ort  # type: ignore

                providers = [p for p in ("MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider")
                             if p in ort.get_available_providers()]
                self._rife_session = ort.InferenceSession(str(path), providers=providers)
            except Exception:
                self._rife_session = None

    def interpolate_pair(self, frame0: np.ndarray, frame1: np.ndarray, t: float = 0.5) -> np.ndarray:
        """Synthesize an intermediate frame at timestep t in (0, 1) between frame0 and frame1."""
        if self._rife_session is not None and abs(t - 0.5) < 1e-3:
            try:
                return self._run_rife_onnx(frame0, frame1)
            except Exception:
                pass

        # Bidirectional optical-flow intermediate warping (works on any resolution with zero extra downloads)
        h, w = frame0.shape[:2]
        scale = min(1.0, 720.0 / max(h, w))
        fw, fh = max(64, int(w * scale)), max(64, int(h * scale))
        s0 = cv2.resize(frame0, (fw, fh), interpolation=cv2.INTER_AREA)
        s1 = cv2.resize(frame1, (fw, fh), interpolation=cv2.INTER_AREA)

        flow_01 = compute_optical_flow(s0, s1)
        flow_10 = compute_optical_flow(s1, s0)

        f01 = cv2.resize(flow_01, (w, h), interpolation=cv2.INTER_LINEAR)
        f10 = cv2.resize(flow_10, (w, h), interpolation=cv2.INTER_LINEAR)
        f01[..., 0] *= w / float(fw)
        f01[..., 1] *= h / float(fh)
        f10[..., 0] *= w / float(fw)
        f10[..., 1] *= h / float(fh)

        w0 = warp_image_with_flow(frame0, -t * f01)
        w1 = warp_image_with_flow(frame1, -(1.0 - t) * f10)
        mid = w0.astype(np.float32) * (1.0 - t) + w1.astype(np.float32) * t
        return np.clip(mid, 0.0, 255.0).astype(np.uint8)

    def _run_rife_onnx(self, f0: np.ndarray, f1: np.ndarray) -> np.ndarray:
        assert self._rife_session is not None
        h, w = f0.shape[:2]
        ph = ((h + 31) // 32) * 32
        pw = ((w + 31) // 32) * 32
        p0 = cv2.copyMakeBorder(f0, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT101)
        p1 = cv2.copyMakeBorder(f1, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT101)
        t0 = p0.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        t1 = p1.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        in_names = [i.name for i in self._rife_session.get_inputs()]
        if len(in_names) == 1:
            inp = {in_names[0]: np.concatenate([t0, t1], axis=1)}
        else:
            inp = {in_names[0]: t0, in_names[1]: t1}
        out = self._rife_session.run(None, inp)[0][0].transpose(1, 2, 0)
        out = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
        return out[:h, :w]

    def expand_sequence(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Interpolate a single scene's frame list by cfg.multiplier (e.g. 2x)."""
        if not self.cfg.enabled or self.cfg.multiplier <= 1 or len(frames) < 2:
            return frames
        mult = max(2, int(self.cfg.multiplier))
        expanded: list[np.ndarray] = []
        for i in range(len(frames) - 1):
            expanded.append(frames[i])
            for step in range(1, mult):
                t = step / float(mult)
                expanded.append(self.interpolate_pair(frames[i], frames[i + 1], t=t))
        expanded.append(frames[-1])
        return expanded
