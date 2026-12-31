#!/usr/bin/env python3
"""Download pretrained models ClearView can use out of the box into checkpoints/.

Upscalers load through spandrel; censor detectors are YOLO-seg ONNX files (Lada's come as Ultralytics
.pt checkpoints and are converted to ONNX after download). Downloads go to a temporary file first and are only
moved into place once the byte count matches the expected size, so an interrupted download is
never mistaken for a finished one. Re-running skips files that are already complete.

    python scripts/download_models.py                 # default set (upscalers, big-LaMa, detectors)
    python scripts/download_models.py --list
    python scripts/download_models.py --only realesrgan-anime
    python scripts/download_models.py --verify        # also check each file loads in spandrel
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "checkpoints"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    size_bytes: int
    purpose: str
    license: str
    default: bool = True
    sha256: str | None = None  # checked when known (Hugging Face publishes it for LFS files)
    yolo_export: bool = False  # Ultralytics .pt checkpoint: convert to ONNX next to it after download


MODELS: list[ModelSpec] = [
    ModelSpec(
        key="realesrgan-anime",
        filename="RealESRGAN_x4plus_anime_6B.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        size_bytes=17_938_799,
        purpose="4x upscaler for 2D anime / illustration",
        license="BSD-3-Clause",
    ),
    ModelSpec(
        key="realesrgan-photo",
        filename="RealESRGAN_x4plus.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        size_bytes=67_040_989,
        purpose="4x upscaler for real photos / camera footage",
        license="BSD-3-Clause",
    ),
    # Real-ESRGAN's compact (SRVGGNet) model for anime video: about 12x faster than the anime 6B model on
    # a 4-core CPU (720p frame: ~4 s vs ~50 s), so the CPU-only laptop preset uses it.
    ModelSpec(
        key="realesrgan-animevideo",
        filename="realesr-animevideov3.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        size_bytes=2_504_012,
        purpose="Fast compact 4x upscaler for anime video (for CPU-only machines)",
        license="BSD-3-Clause",
        sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
    ),
    # Sanster's big-lama.pt is TorchScript, which PyTorch 2.16+ can no longer load (torch.jit.load
    # was removed). This is the same generator converted to a plain safetensors state dict; keys use a
    # "generator." prefix, which media_restorer.models.lama maps onto spandrel's LaMa.
    ModelSpec(
        key="big-lama",
        filename="big-lama.safetensors",
        url="https://huggingface.co/michaelgold/big-lama/resolve/98ab7cface89a594b381f32fc7a9f2cae3f91ccc/big-lama.safetensors",
        size_bytes=204_342_884,
        purpose="LaMa inpainter (fills masked / mosaicked regions; trained on photos)",
        license="Apache-2.0 (LaMa)",
        sha256="326ae1889b92d07c8819c35eaf561f8b290d057536eeb12524b72997f31005ec",
    ),
    # Censor detectors (segmenter.backend / --detector). Both projects publish them under AGPL-3.0;
    # ClearView downloads them at setup time and does not ship them.
    ModelSpec(
        key="kitsumed-detector",
        filename="detectors/kitsumed_2d_censor_seg_fp16.onnx",
        url="https://huggingface.co/kitsumed/yolov11m_seg-2d-censorship-detection/resolve/"
        "3acab0bd97658a9c63fcb4a577eec815e4b38641/model_fp16_dynamic.onnx",
        size_bytes=45_170_538,
        purpose="Censor detector for 2D/anime: censor bars and pixelation (YOLO11m-seg)",
        license="AGPL-3.0",
        sha256="c58d61183be02522a10ef915c554f85de75f3064017e4904bf3c501809f309b9",
    ),
    ModelSpec(
        key="lada-detector",
        filename="detectors/lada_mosaic_detection_model_v4_accurate.pt",
        url="https://huggingface.co/ladaapp/lada/resolve/"
        "bcf461d46d9a98981fc64b815df5178f42215cdf/lada_mosaic_detection_model_v4_accurate.pt",
        size_bytes=45_136_630,
        purpose="Mosaic detector for live-action footage, accurate (Lada v4)",
        license="AGPL-3.0",
        sha256="c244d7e49d8f88e264b8dc15f91fb21f5908ad8fb6f300b7bc88462d0801bc1f",
        yolo_export=True,
    ),
    ModelSpec(
        key="lada-fast-detector",
        filename="detectors/lada_mosaic_detection_model_v4_fast.pt",
        url="https://huggingface.co/ladaapp/lada/resolve/"
        "bcf461d46d9a98981fc64b815df5178f42215cdf/lada_mosaic_detection_model_v4_fast.pt",
        size_bytes=5_981_796,
        purpose="Mosaic detector for live-action footage, fast (Lada v4)",
        license="AGPL-3.0",
        sha256="9a6b660d1d3e3797d39515e08b0e72fcc59815f38279faa7a4ab374ab2c1e3b4",
        yolo_export=True,
    ),
]

# Ultralytics is only needed to turn Lada's .pt checkpoints into ONNX. It is AGPL-3.0, so it is
# installed into a throwaway folder for the conversion instead of becoming a ClearView dependency.
# The pinned version matches the one the kitsumed ONNX was exported with.
ULTRALYTICS_EXPORT_PKGS = ["ultralytics==8.4.162", "ultralytics-thop==2.2.7", "psutil", "polars"]
_EXPORT_SCRIPT = """
import sys
from ultralytics import YOLO
print(YOLO(sys.argv[1], task="segment").export(
    format="onnx", dynamic=True, simplify=False, half=False, device="cpu", imgsz=640, opset=17))
"""

BY_KEY = {m.key: m for m in MODELS}


def model_path(spec: ModelSpec, dest_dir: Path = DEFAULT_DIR) -> Path:
    return dest_dir / spec.filename


def _human(n: int) -> str:
    return f"{n / 1_000_000:.1f} MB"


def download(spec: ModelSpec, dest_dir: Path) -> Path:
    dest = model_path(spec, dest_dir)
    if dest.is_file() and dest.stat().st_size == spec.size_bytes:
        print(f"[models] {spec.filename}: already present ({_human(spec.size_bytes)})")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[models] {spec.filename}: downloading {_human(spec.size_bytes)} from {spec.url}")
    req = urllib.request.Request(spec.url, headers={"User-Agent": "clearview-model-downloader"})
    received = 0
    digest = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            digest.update(chunk)
            received += len(chunk)
            pct = 100.0 * received / spec.size_bytes
            print(f"\r[models]   {_human(received)} / {_human(spec.size_bytes)} ({pct:5.1f}%)", end="", flush=True)
    print()

    if received != spec.size_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"{spec.filename}: got {received} bytes, expected {spec.size_bytes}. "
            "The upstream file may have changed; not installing it."
        )
    if spec.sha256 and digest.hexdigest() != spec.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{spec.filename}: SHA-256 mismatch ({digest.hexdigest()}); not installing it.")
    tmp.replace(dest)
    return dest


def export_yolo_onnx(pt_path: Path) -> Path:
    """Convert an Ultralytics segmentation checkpoint to ONNX next to it; skip if already converted."""
    onnx_path = pt_path.with_suffix(".onnx")
    if onnx_path.is_file() and onnx_path.stat().st_mtime >= pt_path.stat().st_mtime:
        print(f"[models] {onnx_path.name}: already converted")
        return onnx_path
    print(f"[models] {pt_path.name}: converting to ONNX (temporary ultralytics install)")
    with tempfile.TemporaryDirectory(prefix="clearview-ultralytics-") as tmp:
        pkgs, cfg = Path(tmp) / "pkgs", Path(tmp) / "cfg"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(pkgs),
             *ULTRALYTICS_EXPORT_PKGS],
            check=True,
        )
        env = {**os.environ, "PYTHONPATH": str(pkgs), "YOLO_CONFIG_DIR": str(cfg), "YOLO_OFFLINE": "1"}
        # The checkpoint is a pickle: it is only loaded after its SHA-256 matched the pinned value.
        subprocess.run(
            [sys.executable, "-c", _EXPORT_SCRIPT, pt_path.name], cwd=pt_path.parent, env=env, check=True,
            stdout=subprocess.DEVNULL,
        )
    if not onnx_path.is_file():
        raise RuntimeError(f"{pt_path.name}: ONNX export produced no {onnx_path.name}")
    return onnx_path


def verify_loads(path: Path) -> str:
    """Return a short description of the model spandrel finds in ``path``."""
    # Imported lazily: torch is heavy and not needed for --list.
    if path.suffix in (".onnx", ".pt") and path.parent.name == "detectors":
        # Checked with the onnx package rather than onnxruntime: setup installs onnxruntime later (with
        # the native app's GPU build), and installing a plain CPU build here first would block that.
        import ast

        import onnx

        # No onnx.checker here: kitsumed's fp16 export fails its node-order check yet runs fine in ORT.
        model = onnx.load(str(path.with_suffix(".onnx")))
        meta = {p.key: p.value for p in model.metadata_props}
        if meta.get("task") != "segment" or len(model.graph.output) != 2:
            raise RuntimeError(f"{path.name}: not a YOLO segmentation model (task={meta.get('task')})")
        names = list(ast.literal_eval(meta.get("names", "{}")).values())
        return f"YOLO-seg censor detector, classes {names}"
    if path.suffix == ".safetensors" and "lama" in path.name.lower():
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from media_restorer.models.lama import load_lama

        model = load_lama(path)
        return f"LaMa inpainter, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params"

    import spandrel

    desc = spandrel.ModelLoader().load_from_file(str(path))
    return f"{desc.architecture.name}, {desc.scale}x"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dest", type=Path, default=DEFAULT_DIR, help="Download folder (default: checkpoints/)")
    p.add_argument("--only", nargs="+", choices=sorted(BY_KEY), help="Download only these models")
    p.add_argument("--list", action="store_true", help="List available models and exit")
    p.add_argument("--verify", action="store_true", help="Check every model loads in spandrel after download")
    args = p.parse_args(argv)

    if args.list:
        for m in MODELS:
            mark = "*" if m.default else " "
            print(f"{mark} {m.key:19s} {_human(m.size_bytes):>9s}  {m.purpose} ({m.license})")
        print("* = downloaded by default")
        return 0

    specs = [BY_KEY[k] for k in args.only] if args.only else [m for m in MODELS if m.default]
    for spec in specs:
        path = download(spec, args.dest)
        if spec.yolo_export:
            export_yolo_onnx(path)
        if args.verify:
            print(f"[models] {spec.filename}: loads OK ({verify_loads(path)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
