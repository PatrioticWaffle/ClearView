# ClearView Native (C++20 + Dear ImGui + FFmpeg + ONNX Runtime)

A lightweight native desktop app for **real-time video streaming, local video/image restoration, split-screen before/after preview, and VAAPI hardware-accelerated export** — optimized for Debian 13 and AMD Radeon 780M (`gfx1103`, 16 GB shared DDR5).

---

## 1. Install Build Dependencies (Debian 13)

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config git \
  libsdl2-dev libgl1-mesa-dev \
  libavformat-dev libavcodec-dev libswscale-dev libavutil-dev \
  mesa-va-drivers vainfo
```

---

## 2. Enable ONNX Runtime (1-Command Setup)

Run the included setup script from the repository root to automatically stage ONNX Runtime shared libraries + matching C++ headers into `native/third_party/onnxruntime/` and rebuild `clearview` with `HAVE_ONNXRUNTIME=1`:

```bash
# Recommended on AMD Radeon 780M (installs/links onnxruntime-rocm via .venv, with automatic CPU fallback):
bash native/scripts/setup_onnxruntime.sh --rocm

# Or CPU-only ONNX Runtime:
bash native/scripts/setup_onnxruntime.sh --cpu

# Or reuse an existing venv that already has onnxruntime / onnxruntime-ep-migraphx installed:
bash native/scripts/setup_onnxruntime.sh --from-venv /path/to/.venv
```

---

## 3. Build & Run

```bash
cd ClearView/native
cmake -B build -DCMAKE_BUILD_TYPE=Release
# Or with ONNX Runtime:
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$PWD/third_party/onnxruntime"

cmake --build build -j"$(nproc)"
./build/clearview
```

---

## 4. Export Models From Python to ONNX

From the repository root (inside your PyTorch ROCm `.venv`):

```bash
# Export your trained ClearView models (or any Spandrel .pth/.safetensors upscaler) to ONNX
python scripts/export_onnx.py \
  --model all \
  --config configs/ryzen_780m_laptop.yaml \
  --output-dir onnx_models \
  --fp16
```

Then load `onnx_models/segmenter.onnx`, `onnx_models/inpainter.onnx`, and `onnx_models/upscaler_4x.onnx` inside the ClearView Native sidebar.

---

## Features
- **Sources:** Local video files (`.mp4`, `.mkv`, `.mov`, `.webm`), images (`.png`, `.jpg`, `.webp`), and live network streams (`rtsp://`, `http://`, `https://`, `.m3u8` HLS).
- **Interactive Viewport:** Draggable Before/After split-screen wipe, red occlusion mask overlay toggle, zoom/fit controls, play/pause/seek bar.
- **16 GB Shared-Memory Architecture:** Bounded 3-frame ring buffers, ROI-cropped inpainting with feathered Gaussian blending, overlapping feathered tiled upscaling, and 3-frame temporal mask union.
- **Hardware Export:** Native `libavcodec` **VAAPI (`h264_vaapi` / `hevc_vaapi`)** hardware encoder (uses Radeon 780M VCN 4.0) with automatic `libx264` software fallback.
