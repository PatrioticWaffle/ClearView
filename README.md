# ClearView — AI Media Restorer & Upscaler (ROCm & NVIDIA CUDA/TensorRT Edition)

A modular PyTorch + Native C++20 pipeline and custom training scaffold for **2D animations & real images/videos**, combining:
1. **Model A — Frequency-Aware Occlusion Segmenter:** Detects mosaics, solid bars, and blur patches using RGB + high-pass residual + Sobel grid features.
2. **Model B — FFC-UNet Inpainter / Depixelator:** Fast Fourier Convolution U-Net that reconstructs masked/mosaicked regions (preserving low-frequency color hints from mosaics).
3. **Model C — Compact Upscaler + `spandrel` Adapter:** Trainable lightweight SPAN-inspired super-resolution model, plus drop-in support for off-the-shelf `spandrel` weights (Real-ESRGAN, SPAN, SwinIR, HAT, DAT).
4. **Hardware-Accelerated Pipeline (AMD ROCm & NVIDIA Blackwell/RTX):** Sequential pass-by-pass model offloading, ROI crop-inpaint-blend, overlapped tiled upscaling, RIFE/DIS frame interpolation, temporal consistency locking, NVENC (`av1_nvenc` / `hevc_nvenc` / `h264_nvenc`) & VAAPI (`h264_vaapi`) hardware video encoding, and 100% offline execution.

---

## 1A. 1-Command Setup on Fedora Linux + NVIDIA GeForce RTX 5060 (Blackwell)

For Fedora Workstation (41/42+) with an **NVIDIA GeForce RTX 5060 (8 GB GDDR7, Blackwell `sm_120`, 9th-Gen NVENC)** or RTX 5060 Ti:

```bash
git clone https://github.com/PatrioticWaffle/ClearView.git
cd ClearView

# Installs RPM Fusion full FFmpeg (NVENC/NVDEC), SDL2/OpenGL/CMake dev packages,
# PyTorch CUDA 12.8+ (sm_120), onnxruntime-gpu, exports dynamic ONNX models,
# compiles ClearView Native with CUDA/TensorRT, and installs the `clearview` alias:
bash scripts/setup_fedora_rtx5060.sh

source ~/.bashrc
clearview-test     # Verify ONNX Runtime GPU + pipeline
clearview          # Launch native desktop app from anywhere
```

* **RTX 5060 (8 GB GDDR7) preset:** `--config configs/fedora_rtx5060.yaml` (`bfloat16`, `tile_size: 384`, `hevc_nvenc` / `av1_nvenc`).
  *(If you have the **16 GB RTX 5060 Ti**, you can raise `upscaler.tile_size` to `512` and `video.chunk_size` to `24` in `configs/fedora_rtx5060.yaml`.)*

---

## 1B. Setup on AMD ROCm (Debian 13 / Ryzen 7 250 + Radeon 780M)

```bash
# System dependencies (use Debian's inbox amdgpu driver—do not install Ubuntu amdgpu-dkms)
sudo apt update && sudo apt install -y \
  ffmpeg mesa-va-drivers vainfo python3-venv python3-dev libatomic1 libquadmath0 \
  build-essential cmake pkg-config libsdl2-dev libgl1-mesa-dev \
  libavformat-dev libavcodec-dev libswscale-dev libavutil-dev zenity
sudo usermod -aG render,video "$USER"   # log out/in after adding groups

git clone https://github.com/PatrioticWaffle/ClearView.git
cd ClearView
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 1. Install PyTorch for ROCm (for Ryzen 7 250 / Radeon 780M gfx1103, grab the ROCm pip command from:
#    https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html )

# 2. Install ClearView and ML/ONNX extras
pip install -e ".[ml,dev]"

# 3. Export dynamic-shape ONNX models & build Native C++ app with ONNX Runtime linked
python scripts/export_onnx.py --model all --config configs/ryzen_780m_laptop.yaml --output-dir onnx_models
bash native/scripts/setup_onnxruntime.sh --rocm

# 4. Install the `clearview` shell alias & desktop launcher
bash scripts/install_alias.sh
source ~/.bashrc
clearview-test
clearview
```

* **Desktop 16 GB VRAM:** use `--config configs/default.yaml`
* **Laptop iGPU (Ryzen 7 250 / Radeon 780M, 16 GB shared DDR5):** use `--config configs/ryzen_780m_laptop.yaml`

---

## 2. Shell Aliases (`clearview`)

Running `bash scripts/install_alias.sh` adds `~/.local/bin/clearview`, a desktop app entry, and shell aliases to `~/.bashrc` / `~/.zshrc` so you can run ClearView from any directory:

| Command | Description |
| :--- | :--- |
| `clearview` | Launch the native C++20 desktop GUI (auto-loads `onnx_models/*.onnx`) |
| `clearview path/to/media.mp4` | Open an image, video, or `rtsp://` / `.m3u8` stream directly in the GUI |
| `clearview-test` | Run headless diagnostic self-test (`HAVE_ONNXRUNTIME`, model loading, inference) |
| `clearview-cli -i in.png -o out.png -c configs/fedora_rtx5060.yaml` | Run the full Python restoration/upscaling pipeline from any folder |
| `clearview-queue add ./inputs -o ./outputs` | Add a folder of images/videos to the crash-resilient batch queue |
| `clearview-export-onnx --model all --config configs/fedora_rtx5060.yaml` | Re-export trained PyTorch or `spandrel` checkpoints to `onnx_models/` |

---

## 3. Quick Start (Python CLI & Batch Queue)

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
# Single image (Fedora RTX 5060 preset)
python scripts/run_pipeline.py \
  --input path/to/input.png \
  --output outputs/restored.png \
  --config configs/fedora_rtx5060.yaml

# Video (chunked pass-by-pass offloading + NVENC/VAAPI encode + FFmpeg audio copy)
python scripts/run_pipeline.py \
  --input path/to/clip.mp4 \
  --output outputs/restored.mp4 \
  --config configs/fedora_rtx5060.yaml
```

You can also pass any off-the-shelf `spandrel`-compatible upscaler checkpoint (`.pth`/`.safetensors`, such as Real-ESRGAN, SPAN, SwinIR, HAT, or DAT) via `upscaler.spandrel_weights` in your YAML config.

---

## 4. Training Your Custom Models

Train models independently in order (use `configs/fedora_rtx5060.yaml` on 8 GB RTX 5060, or `configs/default.yaml` on 16 GB GPUs):

```bash
# 1. Model A: Occlusion Segmenter (fastest to converge)
python -m media_restorer.training.train_segmenter \
  --data-dir data/clean_images \
  --output-dir checkpoints/segmenter \
  --config configs/fedora_rtx5060.yaml

# 2. Model B: FFC-UNet Inpainter + PatchGAN
python -m media_restorer.training.train_inpainter \
  --data-dir data/clean_images \
  --output-dir checkpoints/inpainter \
  --config configs/fedora_rtx5060.yaml

# 3. Model C: Compact Upscaler
python -m media_restorer.training.train_upscaler \
  --data-dir data/clean_images \
  --output-dir checkpoints/upscaler \
  --config configs/fedora_rtx5060.yaml
```

---

## 5. Project Layout

```text
configs/
  default.yaml                      # Desktop 16 GB ROCm/CUDA defaults
  fedora_rtx5060.yaml               # Fedora + NVIDIA GeForce RTX 5060 (Blackwell sm_120, 8 GB GDDR7, NVENC)
  ryzen_780m_laptop.yaml            # Debian 13 + Ryzen 7 250 / Radeon 780M (16 GB shared DDR5, VAAPI)
native/                             # Native C++20 desktop app (Dear ImGui + FFmpeg + ONNX Runtime)
  CMakeLists.txt
  scripts/setup_onnxruntime.sh      # 1-command ONNX Runtime SDK linker (--cuda / --rocm / --cpu)
  src/media/                        # Native libavformat/libavcodec (NVDEC/VAAPI decode + NVENC/VAAPI encode)
  src/ai/                           # ONNX Runtime engine (CUDA/TensorRT/ROCm/MIGraphX/CPU) + 3-stage pipeline
  src/engine/                       # Async streaming, playback, seeking, and live recording worker
  src/ui/                           # Interactive Before/After split-screen wipe, brush mask & file picker UI
src/media_restorer/                 # Python training & CLI inference package
scripts/
  clearview-launch.sh               # Smart CWD-independent native app launcher (wires .venv GPU libs)
  install_alias.sh                  # Installs `clearview` aliases, ~/.local/bin symlink & desktop entry
  setup_fedora_rtx5060.sh           # Automated Fedora + NVIDIA RTX 5060 setup script
  export_onnx.py                    # Dynamic-shape single-file ONNX exporter
  run_pipeline.py                   # Single-file CLI runner
  run_queue.py                      # Crash-resilient persistent batch queue
tests/                              # Smoke tests
```

---

## 6. Hardware Tuning Tips
- **NVIDIA RTX 5060 (8 GB GDDR7, Fedora):** Blackwell (`sm_120`) requires PyTorch built with **CUDA 12.8+ (`cu128`)** (`setup_fedora_rtx5060.sh` installs this automatically) and RPM Fusion `ffmpeg` for hardware **9th-Gen NVENC** (`hevc_nvenc` / `av1_nvenc`).
- **AMD ROCm Precision:** `bfloat16` is recommended on RDNA3/RDNA4 (RX 7000/9000 & Radeon 780M). On RDNA2 (RX 6000 series), switch `runtime.dtype` to `float16`.
- **16 GB Shared DDR5 Laptops:** Use `configs/ryzen_780m_laptop.yaml` (`chunk_size: 10`, `tile_size: 256`, `h264_vaapi`).
