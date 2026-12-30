#!/usr/bin/env python3
"""Download pretrained models ClearView can use out of the box into checkpoints/.

Every model here loads through spandrel. Downloads go to a temporary file first and are only
moved into place once the byte count matches the expected size, so an interrupted download is
never mistaken for a finished one. Re-running skips files that are already complete.

    python scripts/download_models.py                 # default set (both Real-ESRGAN upscalers)
    python scripts/download_models.py --list
    python scripts/download_models.py --only realesrgan-anime
    python scripts/download_models.py --verify        # also check each file loads in spandrel
"""

from __future__ import annotations

import argparse
import hashlib
import sys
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
]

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

    dest_dir.mkdir(parents=True, exist_ok=True)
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


def verify_loads(path: Path) -> str:
    """Return a short description of the model spandrel finds in ``path``."""
    # Imported lazily: torch is heavy and not needed for --list.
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
            print(f"{mark} {m.key:18s} {_human(m.size_bytes):>9s}  {m.purpose} ({m.license})")
        print("* = downloaded by default")
        return 0

    specs = [BY_KEY[k] for k in args.only] if args.only else [m for m in MODELS if m.default]
    for spec in specs:
        path = download(spec, args.dest)
        if args.verify:
            print(f"[models] {spec.filename}: loads OK ({verify_loads(path)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
