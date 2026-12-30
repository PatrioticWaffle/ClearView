# ClearView — AI Media Restorer & Upscaler (ROCm Edition)

A modular PyTorch pipeline and custom training scaffold for **2D animations & real images/videos**, combining:
1. **Model A — Frequency-Aware Occlusion Segmenter:** Detects mosaics, solid bars, and blur patches using RGB + high-pass residual + Sobel grid features.
2. **Model B — FFC-UNet Inpainter / Depixelator:** Fast Fourier Convolution U-Net that reconstructs masked/mosaicked regions (preserving low-frequency color hints from mosaics).
3. **Model C — Compact Upscaler + `spandrel` Adapter:** Trainable lightweight SPAN-inspired super-resolution model, plus drop-in support for off-the-shelf `spandrel` weights (Real-ESRGAN, SPAN, SwinIR, HAT).
4. **ROCm VRAM-Safe Pipeline:** Sequential pass-by-pass model offloading, ROI crop-inpaint-blend, tiled upscaling, temporal mask smoothing, VAAPI hardware video encoding (`h264_vaapi`), and chunked `ffmpeg` video streaming with lossless audio passthrough.

---

## 1. Setup on AMD ROCm (Debian 13 / Linux)

```bash
# System dependencies (use Debian's inbox amdgpu driver—do not install Ubuntu amdgpu-dkms)
sudo apt update && sudo apt install -y ffmpeg mesa-va-drivers vainfo python3-venv python3-dev libatomic1 libquadmath0
sudo usermod -aG render,video "$USER"   # log out/in after adding groups

git clone https://github.com/PatrioticWaffle/ClearView.git
cd ClearView
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 1. Install PyTorch for ROCm (for Ryzen 7 250 / Radeon 780M gfx1103, grab the exact ROCm 10.2 pip command from:
#    https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html )

# 2. Install ClearView and ML extras
pip install -e ".[ml,dev]"

# Verify ROCm sees your GPU (PyTorch uses the cuda API under ROCm)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest tests/test_smoke.py
```

* **Desktop 16 GB VRAM:** use `--config configs/default.yaml`
* **Laptop iGPU (Ryzen 7 250 / Radeon 780M, 16 GB shared DDR5):** use `--config configs/ryzen_780m_laptop.yaml`

---

## 2. Quick Start

### A. Preview the Synthetic Dataset
Place a folder of clean, high-resolution images in `data/clean_images/` and inspect generated `(degraded, mask, clean)` triplets:

```bash
python scripts/preview_dataset.py \
  --input-dir data/clean_images \
  --output-dir outputs/dataset_preview \
  --count 12
```

### B. Run the Inference Pipeline
Images or videos are auto-detected from the file extension:

```bash
# Single image (uses default config or custom model checkpoints)
python scripts/run_pipeline.py \
  --input path/to/input.png \
  --output outputs/restored.png \
  --config configs/default.yaml

# Video (chunked pass-by-pass offloading + FFmpeg audio copy)
python scripts/run_pipeline.py \
  --input path/to/clip.mp4 \
  --output outputs/restored.mp4 \
  --config configs/default.yaml
```

You can also pass an off-the-shelf `spandrel`-compatible upscaler checkpoint (`.pth`/`.safetensors`, such as SPAN or Real-ESRGAN) via `upscaler.spandrel_weights` in `configs/default.yaml`.

---

## 3. Training Your Custom Models (16 GB VRAM)

Train models independently in order:

```bash
# 1. Model A: Occlusion Segmenter (~8-10 GB VRAM, fastest to converge)
python -m media_restorer.training.train_segmenter \
  --data-dir data/clean_images \
  --output-dir checkpoints/segmenter \
  --config configs/default.yaml

# 2. Model B: FFC-UNet Inpainter + PatchGAN (~11-13 GB VRAM)
python -m media_restorer.training.train_inpainter \
  --data-dir data/clean_images \
  --output-dir checkpoints/inpainter \
  --config configs/default.yaml

# 3. Model C: Compact Upscaler (Stage 1 PSNR warmup -> Stage 2 GAN/perceptual)
python -m media_restorer.training.train_upscaler \
  --data-dir data/clean_images \
  --output-dir checkpoints/upscaler \
  --config configs/default.yaml
```

---

## 4. Native C++20 Desktop App (Streaming, Split-Screen Preview & VAAPI Export)

ClearView includes a lightweight native desktop app (`native/`) built in **C++20 + Dear ImGui (SDL2/OpenGL3) + FFmpeg (`libav*`) + ONNX Runtime** for local videos, images, and live **RTSP / HLS / HTTP** streams:

```bash
# 1. Install Debian 13 build libraries
sudo apt update && sudo apt install -y \
  build-essential cmake pkg-config git \
  libsdl2-dev libgl1-mesa-dev \
  libavformat-dev libavcodec-dev libswscale-dev libavutil-dev \
  mesa-va-drivers vainfo

# 2. Export ClearView (or Spandrel) weights to ONNX from your Python venv
python scripts/export_onnx.py --model all --config configs/ryzen_780m_laptop.yaml --output-dir onnx_models --fp16

# 3. Build & run ClearView Native (see native/README.md to link ONNX Runtime ROCm/MIGraphX)
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
# With ONNX Runtime SDK:
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build -j"$(nproc)"
./build/clearview
```

---

## 5. Project Layout

```text
configs/
  default.yaml                      # Desktop 16 GB ROCm defaults
  ryzen_780m_laptop.yaml            # Debian 13 + Ryzen 7 250 / Radeon 780M (16 GB shared DDR5)
native/                             # Native C++20 desktop app (Dear ImGui + FFmpeg + ONNX Runtime)
  CMakeLists.txt
  src/media/                        # Native libavformat/libavcodec/VAAPI reader & writer
  src/ai/                           # ONNX Runtime engine (MIGraphX/ROCm/CPU) + 3-stage ROI/tiled pipeline
  src/engine/                       # Async streaming, playback, seeking, and live recording worker
  src/ui/                           # Interactive Before/After split-screen wipe & mask overlay UI
src/media_restorer/                 # Python ROCm training & CLI inference package
scripts/                            # CLI runner, dataset previewer, and ONNX exporter (export_onnx.py)
tests/                              # Smoke tests
```

---

## 6. ROCm 16 GB VRAM Tuning Tips
- **Precision:** `bfloat16` is recommended on RDNA3/RDNA4 (RX 7000/9000 & Radeon 780M). On RDNA2 (RX 6000 series), switch `runtime.dtype` to `float16`.
- **16 GB Shared DDR5 Laptops:** Use `configs/ryzen_780m_laptop.yaml` (`chunk_size: 10`, `tile_size: 256`, `h264_vaapi`).
- **Tiled Upscaling:** Reduce `upscaler.tile_size` to `256` if using heavier `spandrel` models.
