#!/usr/bin/env bash
# End-to-end ClearView setup for Fedora Linux + NVIDIA GeForce RTX 5060 (Blackwell, sm_120).
# Installs Fedora C++/FFmpeg/SDL2 dev packages, PyTorch CUDA 12.8+ (Blackwell support),
# onnxruntime-gpu (CUDA + TensorRT), compiles ClearView Native, exports FP16 ONNX models,
# runs --self-test, and installs the `clearview` shell alias & desktop launcher.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== ClearView Setup: Fedora + NVIDIA GeForce RTX 5060 (Blackwell) ==="

# 1. Check Fedora package manager & RPM Fusion FFmpeg (for NVENC / NVDEC / H.264 / HEVC / AV1)
if command -v dnf >/dev/null 2>&1; then
  echo "[1/6] Installing Fedora build & multimedia dependencies via dnf..."
  FEDORA_VER="$(rpm -E %fedora)"
  if ! rpm -q rpmfusion-free-release >/dev/null 2>&1; then
    echo "      Enabling RPM Fusion Free & Nonfree repositories (for full FFmpeg + NVENC)..."
    sudo dnf install -y \
      "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-${FEDORA_VER}.noarch.rpm" \
      "https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-${FEDORA_VER}.noarch.rpm" || true
  fi

  # Swap limited ffmpeg-free with full RPM Fusion ffmpeg if ffmpeg-free is installed
  if rpm -q ffmpeg-free >/dev/null 2>&1; then
    sudo dnf swap -y ffmpeg-free ffmpeg --allowerasing || true
  fi

  sudo dnf install -y \
    gcc-c++ cmake make pkgconf-pkg-config git curl \
    SDL2-devel mesa-libGL-devel \
    ffmpeg ffmpeg-devel \
    python3 python3-devel python3-virtualenv zenity
else
  echo "[1/6] Non-dnf system detected; skipping dnf package installation."
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "      Detected NVIDIA GPU:"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found. If you haven't installed the NVIDIA driver on Fedora yet:"
  echo "  sudo dnf install -y akmod-nvidia xorg-x11-drv-nvidia-cuda && sudo reboot"
fi

# 2. Create Python virtualenv & install PyTorch with CUDA 12.8+ (required for RTX 5060 sm_120)
echo "[2/6] Setting up Python virtualenv (.venv) with Blackwell-compatible PyTorch (cu128)..."
python3 -m venv "$REPO_ROOT/.venv"
source "$REPO_ROOT/.venv/bin/activate"
pip install --upgrade pip

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[ml,dev]"
pip install --upgrade onnxruntime-gpu

python -c "
import torch
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0), '| Arch list:', torch.cuda.get_arch_list())
"

# 3. Export FP16 ONNX models configured for RTX 5060
echo "[3/6] Exporting ClearView ONNX models (configs/fedora_rtx5060.yaml)..."
python "$REPO_ROOT/scripts/export_onnx.py" \
  --model all \
  --config "$REPO_ROOT/configs/fedora_rtx5060.yaml" \
  --output-dir "$REPO_ROOT/onnx_models" \
  --fp16

# 4. Link ONNX Runtime GPU (CUDA + TensorRT) & compile ClearView Native C++20 binary
echo "[4/6] Building ClearView Native with ONNX Runtime CUDA/TensorRT + NVENC..."
bash "$REPO_ROOT/native/scripts/setup_onnxruntime.sh" --from-venv "$REPO_ROOT/.venv"

# 5. Install `clearview` alias & Fedora desktop launcher
echo "[5/6] Installing 'clearview' command alias & desktop entry..."
bash "$REPO_ROOT/scripts/install_alias.sh"

# 6. Run end-to-end verification
echo "[6/6] Running ClearView Native self-test..."
"$REPO_ROOT/scripts/clearview-launch.sh" --self-test

echo ""
echo "=== Fedora + RTX 5060 Setup Complete! ==="
echo "Run 'source ~/.bashrc' once, then launch anytime with:  clearview"
