# ClearView Native (C++20 + Dear ImGui + FFmpeg + ONNX Runtime)

A lightweight native desktop app for **real-time video streaming, local video/image restoration, interactive brush masking, split-screen before/after preview, and NVENC / VAAPI hardware-accelerated export** — optimized for both **Fedora + NVIDIA GeForce RTX 5060 (CUDA / TensorRT / NVENC)** and **Debian 13 + AMD Radeon 780M (ROCm / MIGraphX / VAAPI)**.

---

## 1. Install Build Dependencies

### Fedora Linux (NVIDIA RTX 5060)
Or simply run `bash scripts/setup.sh` from the repository root: it detects Fedora/Debian and NVIDIA/AMD and does all of this.
```bash
# Enable RPM Fusion if needed so full FFmpeg (with NVENC/NVDEC) replaces ffmpeg-free:
sudo dnf swap -y ffmpeg-free ffmpeg --allowerasing
sudo dnf install -y gcc-c++ cmake ninja-build pkgconf-pkg-config git \
  SDL2-devel mesa-libGL-devel ffmpeg-devel zenity
```

### Debian 13 (AMD Radeon 780M)
```bash
sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config git \
  libsdl2-dev libgl1-mesa-dev \
  libavformat-dev libavcodec-dev libswscale-dev libavutil-dev \
  mesa-va-drivers vainfo zenity
```

---

## 2. Enable ONNX Runtime & Build (1-Command Setup)

Run the included setup script from the repository root to automatically stage ONNX Runtime shared libraries + matching C++ headers into `native/third_party/onnxruntime/`, rebuild `clearview` with `HAVE_ONNXRUNTIME=1`, and verify via `--self-test`:

```bash
# NVIDIA GeForce RTX 5060 / CUDA GPUs (installs/links onnxruntime-gpu + CUDA/cuDNN/TensorRT libs):
bash native/scripts/setup_onnxruntime.sh --cuda

# AMD Radeon 780M / ROCm GPUs (installs/links ROCm/MIGraphX ORT with automatic CPU fallback):
bash native/scripts/setup_onnxruntime.sh --rocm

# CPU-only ONNX Runtime:
bash native/scripts/setup_onnxruntime.sh --cpu
```

---

## 3. Export Dynamic-Shape Models From Python to ONNX

From the repository root (inside your `.venv`):

```bash
# Export ClearView models (or any Spandrel .pth/.safetensors upscaler) with dynamic HxW axes:
python scripts/export_onnx.py \
  --model all \
  --config configs/fedora_rtx5060.yaml \
  --output-dir onnx_models
```
*(Use `--config configs/ryzen_780m_laptop.yaml` on Debian 13 / Radeon 780M.)*

ClearView Native automatically resolves and loads `<repo_root>/onnx_models/*.onnx` at startup regardless of your current working directory.

---

## 4. Install the `clearview` Alias & Launch

```bash
bash scripts/install_alias.sh
source ~/.bashrc

clearview-test             # Diagnostic check (ONNX Runtime + active GPU/CPU provider)
clearview                  # Launch GUI
clearview path/to/clip.mp4 # Open file directly
```

---

## Features
- **Sources:** Local video files (`.mp4`, `.mkv`, `.mov`, `.webm`), images (`.png`, `.jpg`, `.webp`), native Linux **Browse** file picker, and live network streams (`rtsp://`, `http://`, `https://`, `.m3u8` HLS).
- **Interactive Viewport:** Draggable Before/After split-screen wipe, interactive paint/erase mask brush (`Draw Mask`), red occlusion mask overlay toggle, zoom/fit controls, play/pause/seek bar.
- **VRAM-Safe GPU Execution:** ONNX Runtime C++ sessions with `CUDA`, `TensorRT` (FP16 engine cache), `ROCm`, `MIGraphX`, and automatic `CPU` fallback (`arena_extend_strategy = kSameAsRequested` to prevent VRAM spikes on 8 GB RTX 5060 and 16 GB shared DDR5).
- **Hardware Decode & Export:** Native `libavcodec` **NVDEC / VAAPI** hardware decode and **9th-Gen NVENC (`av1_nvenc`, `hevc_nvenc`, `h264_nvenc`) / VAAPI (`h264_vaapi`, `hevc_vaapi`)** hardware encode with automatic `libx264` software fallback.
