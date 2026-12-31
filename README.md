# ClearView — AI Media Restorer & Upscaler (ROCm & NVIDIA CUDA/TensorRT Edition)

A modular PyTorch + Native C++20 pipeline and custom training scaffold for **2D animations & real images/videos**, combining:
1. **Model A — Frequency-Aware Occlusion Segmenter:** Detects mosaics, solid bars, and blur patches using RGB + high-pass residual + Sobel grid features.
2. **Model B — FFC-UNet Inpainter / Depixelator:** Fast Fourier Convolution U-Net that reconstructs masked/mosaicked regions (preserving low-frequency color hints from mosaics).
3. **Model C — Compact Upscaler + `spandrel` Adapter:** Trainable lightweight SPAN-inspired super-resolution model, plus drop-in support for off-the-shelf `spandrel` weights (Real-ESRGAN, SPAN, SwinIR, HAT, DAT).
4. **Hardware-Accelerated Pipeline (AMD ROCm & NVIDIA Blackwell/RTX):** Sequential pass-by-pass model offloading, ROI crop-inpaint-blend, overlapped tiled upscaling, RIFE/DIS frame interpolation, temporal consistency locking, NVENC (`av1_nvenc` / `hevc_nvenc` / `h264_nvenc`) & VAAPI (`h264_vaapi`) hardware video encoding, and 100% offline execution.

---

## 1. One-Command Setup (Debian/Ubuntu, Fedora or Nobara; AMD, NVIDIA, Intel or CPU)

```bash
git clone https://github.com/PatrioticWaffle/ClearView.git
cd ClearView
bash scripts/setup.sh --dry-run   # optional: show what it will do on this machine
bash scripts/setup.sh
```

The installer detects the OS and GPU and sets everything up to match:

| Machine | PyTorch | Preset | Notes |
| :--- | :--- | :--- | :--- |
| AMD Radeon with 8 GB+ VRAM (e.g. RX 7800 XT 16 GB) | ROCm 7.2 | `default.yaml` | A Ryzen desktop iGPU is hidden with `ROCR_VISIBLE_DEVICES` |
| AMD Radeon 780M / 760M iGPU (gfx1103) | CPU | `ryzen_780m_laptop.yaml` | ROCm hangs this GPU on real models. `--gpu amd` forces ROCm (sets `HSA_OVERRIDE_GFX_VERSION=11.0.0` and `MIOPEN_FIND_MODE=FAST`) |
| NVIDIA RTX with 10 GB VRAM or less (e.g. RTX 5060 8 GB) | CUDA 12.8 / 13.0 / 13.2 (newest the driver supports) | `fedora_rtx5060.yaml` | FP16 ONNX, `hevc_nvenc` |
| NVIDIA RTX with more VRAM | as above | `default.yaml` | `hevc_nvenc` |
| Intel Iris Xe / UHD iGPU, or any CPU-only machine with under 12 GB RAM (e.g. ThinkPad L13 Yoga Gen 2: i5-1135G7, 8 GB) | CPU | `intel_iris_xe_laptop.yaml` | AI on the CPU; the iGPU encodes video (`h264_vaapi`). Uses the compact anime-video upscaler |
| No supported GPU, 12 GB+ RAM | CPU | `ryzen_780m_laptop.yaml` | |

What it does:
1. Installs missing system packages with `apt` or `dnf` (RPM Fusion's full FFmpeg on Fedora; Nobara already has RPM Fusion), Intel's VA-API video driver on Intel graphics, and adds you to the `render`/`video` groups on AMD.
2. Creates `.venv` with the matching PyTorch build (replacing a wrong one) and ClearView's dependencies.
3. Writes `.clearview-env` and `configs/local.yaml` for this machine. Every `clearview*` command loads them, so you don't need `--config`.
4. Downloads the Real-ESRGAN anime, anime-video (compact) and photo upscalers, the big-LaMa inpainter and the censor detectors into `checkpoints/` (`scripts/download_models.py --list` shows them), and switches `configs/local.yaml` to use them. If the preset's VA-API encoder doesn't work on this machine it switches to `libx264`.
5. Exports ONNX models into `onnx_models/`: `upscaler_4x.onnx` (anime, loaded by default; the compact anime-video model on the CPU-only laptop preset), `upscaler_4x_photo.onnx`, and `inpainter.onnx` (big-LaMa).
6. Builds ClearView Native against the matching ONNX Runtime and runs its self-test.
7. Installs the `clearview` command, shell aliases and a desktop launcher, then checks PyTorch can use the GPU.

Options: `--gpu amd|nvidia|cpu` (override detection), `--no-system` (no sudo), `--no-models`, `--no-native`.

* **Fedora + NVIDIA:** install the driver first (`sudo dnf install -y akmod-nvidia xorg-x11-drv-nvidia-cuda`, then reboot). The installer stops with this hint if the driver is missing.
* **AMD:** uses Debian's inbox `amdgpu` driver; don't install Ubuntu's `amdgpu-dkms`. If you get added to the `render`/`video` groups, log out and back in before using the GPU.
* **Censor detector:** setup downloads three pretrained YOLO segmentation detectors into `checkpoints/detectors` and selects `kitsumed` (`segmenter.backend: kitsumed`). It marks censor bars and pixelation in 2D/anime. For live-action footage pass `--detector lada` (Lada v4, more accurate) or `--detector lada-fast`; these ignore mosaics over faces. `--detector clearview` uses ClearView's own trainable detector (section 4). The detectors run on the CPU (about 0.1–0.4 s per frame) because ONNX Runtime's ROCm provider gave wrong masks on an RX 7800 XT; on NVIDIA they use CUDA. The desktop app has the same detectors under **Detector** (kitsumed is selected when downloaded), with a **Detector Conf** slider under AI Pipeline Controls; `clearview --detect <image> [model.onnx] [mask.png]` runs just the detector from the command line. Both upstream models are AGPL-3.0: they're downloaded, not shipped with ClearView. Lada publishes Ultralytics `.pt` files, which the downloader converts to ONNX using a temporary `ultralytics` install.
* **Inpainter:** big-LaMa (`inpainter.backend: lama`) fills masked regions using only the pixels around them; it was trained on photos, so on anime it gives smooth, plausible fills rather than drawn detail. It doesn't use the mosaic's colors as a hint the way the custom FFC inpainter (`backend: ffc`, needs training) does. Switch per run with `--inpaint-backend ffc|lama`. On CPU it takes about 4 s per 512×512 masked region.
* **Video page links:** paste a video site's page link into the app (or pass it to `clearview-cli -i`) and yt-dlp finds the actual video. The app streams it; the CLI downloads it (with audio) to `~/.cache/clearview/downloads` first. For sites that need you to be logged in, set `CLEARVIEW_COOKIES_FROM_BROWSER=firefox` (or `chrome`, …) so yt-dlp uses that browser's cookies for the site. `clearview --probe <link>` checks a link without opening the app.
* **Re-running** is safe and refreshes `configs/local.yaml`; put lasting changes in the preset it was generated from.
* **Training on one machine and using the weights on another:** a checkpoint only loads with the same network sizes it was trained with. `default.yaml` and `fedora_rtx5060.yaml` match each other, but `ryzen_780m_laptop.yaml` and `intel_iris_xe_laptop.yaml` use smaller `segmenter`/`inpainter` networks.

---

## 2. Shell Aliases (`clearview`)

`scripts/setup.sh` runs `bash scripts/install_alias.sh`, which adds `~/.local/bin/clearview`, a desktop app entry, and shell aliases to `~/.bashrc` / `~/.zshrc` so you can run ClearView from any directory:

| Command | Description |
| :--- | :--- |
| `clearview` | Launch the native C++20 desktop GUI (auto-loads `onnx_models/*.onnx`) |
| `clearview path/to/media.mp4` | Open an image, video, or `rtsp://` / `.m3u8` stream directly in the GUI |
| `clearview-test` | Run headless diagnostic self-test (`HAVE_ONNXRUNTIME`, model loading, inference) |
| `clearview-cli -i in.png -o out.png` | Run the full Python restoration/upscaling pipeline from any folder (uses this machine's `configs/local.yaml`) |
| `clearview-models --list` | List or download the pretrained models |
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

The pretrained detectors above cover censor detection without training. Train Model A only if they miss the kind of censoring in your footage, then run with `--detector clearview`.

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
  intel_iris_xe_laptop.yaml         # Nobara/Fedora + i5-1135G7 / Iris Xe, 8 GB RAM (CPU AI, VAAPI encode)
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
  setup.sh                          # One-command setup: detects OS + GPU (Debian/Fedora, AMD/NVIDIA/CPU)
  download_models.py                # Pretrained model downloader (Real-ESRGAN anime + photo)
  setup_fedora_rtx5060.sh           # Old name; runs setup.sh
  export_onnx.py                    # Dynamic-shape single-file ONNX exporter
  run_pipeline.py                   # Single-file CLI runner
  run_queue.py                      # Crash-resilient persistent batch queue
tests/                              # Smoke tests
```

---

## 6. Hardware Tuning Tips
- **NVIDIA RTX 5060 (8 GB GDDR7, Fedora):** Blackwell (`sm_120`) requires PyTorch built with **CUDA 12.8+ (`cu128`)** (`scripts/setup.sh` installs this automatically) and RPM Fusion `ffmpeg` for hardware **9th-Gen NVENC** (`hevc_nvenc` / `av1_nvenc`).
- **AMD ROCm Precision:** use `float16` (setup writes it into `configs/local.yaml` on AMD GPUs). MIOpen runs `bfloat16` convolutions on a slow path: Real-ESRGAN was 4x slower in `bfloat16` than in `float16` on an RX 7800 XT, with float16 output within 60 dB PSNR of float32. Setup also sets `MIOPEN_FIND_MODE=FAST` on every AMD GPU; without it MIOpen spends 40-70 s benchmarking each new tile shape.
- **Intel Iris Xe laptops (8 GB RAM):** `configs/intel_iris_xe_laptop.yaml`. PyTorch has no GPU build for 11th-gen Iris Xe, and ONNX Runtime's OpenVINO build has no Python 3.14 wheel (Nobara 44 / Fedora 44), so the AI runs on the CPU in float32 and the iGPU only decodes/encodes video. The upscaler is `realesr-animevideov3` (Real-ESRGAN's compact model for anime video): on 4 cores a 720p frame takes about 4 s instead of about 50 s with the anime 6B model, at half the RAM. A 480x360 test clip ran through detection, big-LaMa and 4x upscaling at about 1.7 s per frame. For sharper stills pass `--spandrel-weights checkpoints/RealESRGAN_x4plus_anime_6B.pth`. On CPU the upscaler uses channels-last memory layout (15-30% faster).
- **16 GB Shared DDR5 Laptops:** Use `configs/ryzen_780m_laptop.yaml` (`chunk_size: 10`, `tile_size: 256`, `h264_vaapi`).
