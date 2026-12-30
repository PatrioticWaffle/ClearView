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

## 2. Enable ONNX Runtime (Optional for Testing, Required for AI Inference)

You can compile and launch the native player immediately **without** ONNX Runtime (it runs in passthrough/preview mode so you can verify RTSP/HLS/local playback and VAAPI export).

To enable AI inference on your **Radeon 780M**:
1. Download or install the Linux x64 **ONNX Runtime C++ SDK** (standard CPU or ROCm/MIGraphX build) and extract it to `native/third_party/onnxruntime/` (so `include/onnxruntime_cxx_api.h` and `lib/libonnxruntime.so` exist).
   - Or point directly to your Python virtualenv's `onnxruntime` CAPI libraries if you installed `onnxruntime-rocm` / `onnxruntime-migraphx` via pip (pair with the matching `onnxruntime_cxx_api.h` headers).
2. Pass `-DONNXRUNTIME_ROOT=/path/to/onnxruntime` to CMake.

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
