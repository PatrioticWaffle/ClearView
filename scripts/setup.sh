#!/usr/bin/env bash
# ClearView one-command setup for Debian/Ubuntu and Fedora (incl. Nobara), on AMD (ROCm), NVIDIA (CUDA) or CPU.
#
# Detects the OS and GPU, then:
#   1. installs missing system packages (apt or dnf; asks for sudo only if something is missing)
#   2. creates .venv with the matching PyTorch build (ROCm / CUDA / CPU) and ClearView's deps
#   3. picks a hardware preset and writes configs/local.yaml + .clearview-env for this machine
#   4. downloads pretrained upscalers, inpainter and censor detectors into checkpoints/
#   5. exports ONNX models for the native app into onnx_models/
#   6. builds ClearView Native against the matching ONNX Runtime and runs its self-test
#   7. installs the `clearview` command, aliases and desktop launcher
#
# Usage: bash scripts/setup.sh [--dry-run] [--gpu auto|amd|nvidia|cpu]
#                              [--no-system] [--no-models] [--no-native]
# Safe to re-run: finished steps are skipped or refreshed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=0
GPU_CHOICE="auto"
DO_SYSTEM=1
DO_MODELS=1
DO_NATIVE=1

# Hardware/OS lookups; overridable so tests can simulate other machines.
OS_RELEASE="${CLEARVIEW_OS_RELEASE:-/etc/os-release}"
KFD_NODES="${CLEARVIEW_KFD_NODES:-/sys/class/kfd/kfd/topology/nodes}"
DRM_CLASS="${CLEARVIEW_DRM_CLASS:-/sys/class/drm}"
MEMINFO="${CLEARVIEW_MEMINFO:-/proc/meminfo}"

usage() { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --gpu) GPU_CHOICE="${2:?--gpu needs a value}"; shift ;;
    --no-system) DO_SYSTEM=0 ;;
    --no-models) DO_MODELS=0 ;;
    --no-native) DO_NATIVE=0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

say()  { printf '\033[1;36m[ClearView]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[ClearView] WARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[ClearView] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }
step() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }

# Run a command, or just print it under --dry-run.
run() {
  if (( DRY_RUN )); then
    printf '  + %s\n' "$*"
  else
    "$@"
  fi
}

# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------
detect_os() {
  OS_FAMILY="other"
  OS_ID=""
  OS_NAME="unknown"
  if [[ -r "$OS_RELEASE" ]]; then
    # shellcheck source=/dev/null
    . "$OS_RELEASE"
    OS_NAME="${PRETTY_NAME:-${ID:-unknown}}"
    OS_ID="${ID:-}"
    case " ${ID:-} ${ID_LIKE:-} " in
      *" debian "*|*" ubuntu "*) OS_FAMILY="debian" ;;
      *" fedora "*|*" rhel "*) OS_FAMILY="fedora" ;;
    esac
  fi
}

# Sets AMD_GFX, AMD_VRAM_MB, AMD_GPU_COUNT, AMD_GPU_INDEX (index among GPU agents, for ROCR_VISIBLE_DEVICES).
# Reads the amdgpu kernel driver's KFD topology directly, so it works before any ROCm userspace exists.
detect_amd() {
  AMD_GFX=""; AMD_VRAM_MB=0; AMD_GPU_COUNT=0; AMD_GPU_INDEX=0
  local props idx=0 best_vram=-1
  for props in "$KFD_NODES"/*/properties; do
    [[ -r "$props" ]] || continue
    local ver minor_dev
    ver="$(awk '$1=="gfx_target_version"{print $2}' "$props")"
    [[ -n "$ver" && "$ver" != "0" ]] || continue      # CPU nodes report 0
    local major=$(( ver / 10000 )) minor=$(( (ver / 100) % 100 )) stepping=$(( ver % 100 ))
    local gfx
    gfx="$(printf 'gfx%d%d%x' "$major" "$minor" "$stepping")"
    minor_dev="$(awk '$1=="drm_render_minor"{print $2}' "$props")"
    local vram_bytes=0 f="$DRM_CLASS/renderD${minor_dev}/device/mem_info_vram_total"
    [[ -r "$f" ]] && vram_bytes="$(cat "$f")"
    local vram_mb=$(( vram_bytes / 1024 / 1024 ))
    if (( vram_mb > best_vram )); then
      best_vram=$vram_mb; AMD_GFX="$gfx"; AMD_VRAM_MB=$vram_mb; AMD_GPU_INDEX=$idx
    fi
    idx=$(( idx + 1 ))
  done
  AMD_GPU_COUNT=$idx
}

# Sets NV_NAME, NV_VRAM_MB, NV_CUDA (driver's max CUDA version, e.g. 13.0). NV_PRESENT=1 if the card exists.
detect_nvidia() {
  NV_PRESENT=0; NV_DRIVER=0; NV_NAME=""; NV_VRAM_MB=0; NV_CUDA=""
  if command -v lspci >/dev/null 2>&1 && lspci -nn 2>/dev/null | grep -E 'VGA|3D|Display' | grep -q '\[10de:'; then
    NV_PRESENT=1
  fi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    NV_PRESENT=1; NV_DRIVER=1
    NV_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
    NV_VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
    NV_CUDA="$(nvidia-smi | grep -o 'CUDA Version: *[0-9.]*' | grep -o '[0-9.]*$' | head -n1)"
  fi
}

# Sets INTEL_GPU_NAME when Intel graphics are present (e.g. "TigerLake-LP GT2 [Iris Xe Graphics]").
# Falls back to sysfs, since lspci (pciutils) may not be installed yet on a fresh system.
detect_intel() {
  INTEL_GPU_NAME=""
  if command -v lspci >/dev/null 2>&1; then
    INTEL_GPU_NAME="$(lspci -nn 2>/dev/null | grep -E 'VGA|3D|Display' | grep '\[8086:' | head -n1 \
      | sed -E 's/^[^:]*:[^:]*: *//; s/ *\[8086:[0-9a-fA-F]{4}\].*$//; s/^Intel Corporation //' || true)"
  fi
  if [[ -z "$INTEL_GPU_NAME" ]]; then
    local v
    for v in "$DRM_CLASS"/*/device/vendor; do
      if [[ -r "$v" && "$(cat "$v")" == "0x8086" ]]; then INTEL_GPU_NAME="Intel graphics"; break; fi
    done
  fi
  return 0
}

# Sets MEM_MB (total RAM in MiB; 0 if unknown).
detect_memory() {
  MEM_MB="$(awk '/^MemTotal:/ {print int($2 / 1024)}' "$MEMINFO" 2>/dev/null || true)"
  [[ "$MEM_MB" =~ ^[0-9]+$ ]] || MEM_MB=0
}

# version_ge A B  -> true if A >= B (dotted versions)
version_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]; }

detect_os
detect_amd
detect_nvidia
detect_intel
detect_memory

GPU="$GPU_CHOICE"
CPU_REASON=""
if [[ "$GPU" == "auto" ]]; then
  if (( NV_PRESENT )); then GPU="nvidia"
  elif [[ -n "$AMD_GFX" ]]; then
    case "$AMD_GFX" in
      # Radeon 780M / 760M: with the gfx1100 override, ROCm 7.2 PyTorch passes small tests but real
      # models (Real-ESRGAN) hit "HW Exception ... GPU Hang" in bf16 and fp32 alike. CPU is stable.
      gfx1103)
        GPU="cpu"
        CPU_REASON="AMD $AMD_GFX is unstable under ROCm (GPU hangs on real models); using CPU. Force ROCm with --gpu amd."
        ;;
      *) GPU="amd" ;;
    esac
  else GPU="cpu"
  fi
fi

HSA_OVERRIDE=""
ROCR_DEVICES=""
case "$GPU" in
  nvidia)
    if (( ! NV_DRIVER )); then
      if [[ "$OS_FAMILY" == "fedora" ]]; then
        die "NVIDIA GPU found but its driver isn't loaded. Install it, reboot, then re-run:
    sudo dnf install -y akmod-nvidia xorg-x11-drv-nvidia-cuda && sudo reboot
(or re-run with --gpu cpu)"
      fi
      die "NVIDIA GPU found but nvidia-smi isn't working. Install the NVIDIA driver, reboot, and re-run (or use --gpu cpu)."
    fi
    if version_ge "$NV_CUDA" 13.2; then TORCH_INDEX="cu132"
    elif version_ge "$NV_CUDA" 13.0; then TORCH_INDEX="cu130"
    elif version_ge "$NV_CUDA" 12.8; then TORCH_INDEX="cu128"
    else die "NVIDIA driver supports CUDA $NV_CUDA; ClearView needs 12.8+ (required for RTX 50-series). Update the driver."
    fi
    ORT_MODE="cuda"
    if (( NV_VRAM_MB <= 10240 )); then PRESET="configs/fedora_rtx5060.yaml"; else PRESET="configs/default.yaml"; fi
    GPU_DESC="$NV_NAME (${NV_VRAM_MB} MiB, driver CUDA $NV_CUDA)"
    ;;
  amd)
    [[ -n "$AMD_GFX" ]] || die "--gpu amd given but no AMD GPU is visible to the amdgpu driver (/sys/class/kfd)."
    TORCH_INDEX="rocm7.2"
    ORT_MODE="rocm"
    # Chips ROCm doesn't ship kernels for, mapped to the closest supported ISA (well-tested community overrides).
    case "$AMD_GFX" in
      gfx1103) HSA_OVERRIDE="11.0.0" ;;                        # Radeon 780M / 760M (Phoenix, Hawk Point)
      gfx1031|gfx1032|gfx1033|gfx1034|gfx1035|gfx1036) HSA_OVERRIDE="10.3.0" ;;  # RX 6700/6600/6500, RDNA2 iGPUs
    esac
    if (( AMD_GPU_COUNT > 1 )); then ROCR_DEVICES="$AMD_GPU_INDEX"; fi  # e.g. hide a Ryzen desktop iGPU
    # Discrete cards report their own VRAM; APUs only a small carve-out of system RAM.
    if (( AMD_VRAM_MB >= 8192 )); then PRESET="configs/default.yaml"; else PRESET="configs/ryzen_780m_laptop.yaml"; fi
    GPU_DESC="AMD $AMD_GFX (${AMD_VRAM_MB} MiB VRAM${HSA_OVERRIDE:+, HSA override $HSA_OVERRIDE}${ROCR_DEVICES:+, using GPU #$ROCR_DEVICES of $AMD_GPU_COUNT})"
    ;;
  cpu)
    TORCH_INDEX="cpu"; ORT_MODE="cpu"; PRESET="configs/ryzen_780m_laptop.yaml"; GPU_DESC="none (CPU only)"
    if [[ -n "$CPU_REASON" ]]; then
      GPU_DESC="CPU only (AMD $AMD_GFX present but not used)"
    elif [[ -n "$INTEL_GPU_NAME" ]]; then
      # PyTorch's Intel GPU (XPU) build doesn't support Iris Xe / UHD iGPUs, so they only do video work.
      GPU_DESC="CPU only (Intel $INTEL_GPU_NAME used for video decode/encode)"
      CPU_REASON="PyTorch has no GPU build for this Intel iGPU, so the AI runs on the CPU; the iGPU handles video through VA-API."
    fi
    # Small CPU-only machines (Iris Xe laptops, 8 GB RAM) get the compact upscaler and smaller chunks.
    if [[ -n "$INTEL_GPU_NAME" && -z "$AMD_GFX" ]] || (( MEM_MB > 0 && MEM_MB < 12288 )); then
      PRESET="configs/intel_iris_xe_laptop.yaml"
    fi
    ;;
  *) die "Unknown --gpu value: $GPU (use auto, amd, nvidia or cpu)" ;;
esac

step "Detected"
say "OS:            $OS_NAME ($OS_FAMILY)"
say "GPU:           $GPU_DESC"
(( MEM_MB > 0 )) && say "Memory:        $MEM_MB MiB"
say "PyTorch build: $TORCH_INDEX"
say "Preset:        $PRESET -> configs/local.yaml"
[[ -n "$CPU_REASON" ]] && say "Note:          $CPU_REASON"
(( DRY_RUN )) && say "Dry run: printing commands only, nothing will change."

PY_SYS="$(command -v python3 || true)"
[[ -n "$PY_SYS" ]] || [[ "$OS_FAMILY" != "other" ]] || die "python3 not found."

# ---------------------------------------------------------------------------------------------
# 1. System packages
# ---------------------------------------------------------------------------------------------
step "1/7 System packages"
if (( ! DO_SYSTEM )); then
  say "Skipped (--no-system)."
elif [[ "$OS_FAMILY" == "debian" ]]; then
  PKGS=(build-essential cmake pkg-config git curl pciutils python3-venv python3-dev
        ffmpeg libavformat-dev libavcodec-dev libswscale-dev libavutil-dev
        libsdl2-dev libgl1-mesa-dev zenity libatomic1)
  [[ "$GPU" == "amd" ]] && PKGS+=(mesa-va-drivers vainfo)
  [[ -n "$INTEL_GPU_NAME" ]] && PKGS+=(intel-media-va-driver vainfo)
  MISSING=()
  for p in "${PKGS[@]}"; do dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || MISSING+=("$p"); done
  if (( ${#MISSING[@]} )); then
    say "Installing: ${MISSING[*]}"
    run sudo apt-get update
    run sudo apt-get install -y "${MISSING[@]}"
  else
    say "All packages already installed."
  fi
elif [[ "$OS_FAMILY" == "fedora" ]]; then
  # Nobara ships RPM Fusion already (with its own repo files), so only add it where it's missing.
  if [[ "$OS_ID" == "nobara" ]] || compgen -G "/etc/yum.repos.d/*rpmfusion*free*.repo" >/dev/null; then
    :
  elif ! rpm -q rpmfusion-free-release >/dev/null 2>&1; then
    say "Enabling RPM Fusion (full FFmpeg with NVENC/NVDEC/HEVC)..."
    FEDORA_VER="$(rpm -E %fedora)"
    run sudo dnf install -y \
      "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-${FEDORA_VER}.noarch.rpm" \
      "https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-${FEDORA_VER}.noarch.rpm"
  fi
  if rpm -q ffmpeg-free >/dev/null 2>&1; then
    say "Swapping ffmpeg-free for RPM Fusion's full ffmpeg..."
    run sudo dnf swap -y ffmpeg-free ffmpeg --allowerasing
  fi
  PKGS=(gcc-c++ cmake make pkgconf-pkg-config git curl pciutils python3 python3-devel
        ffmpeg ffmpeg-devel SDL2-devel mesa-libGL-devel zenity)
  MISSING=()
  for p in "${PKGS[@]}"; do rpm -q "$p" >/dev/null 2>&1 || MISSING+=("$p"); done
  # Iris Xe / UHD video encode: RPM Fusion's full intel-media-driver (Fedora's libva-intel-media-driver
  # lacks the H.264/HEVC encoders). Either one counts as installed; setup tests the encoder later anyway.
  if [[ -n "$INTEL_GPU_NAME" ]] && ! rpm -q intel-media-driver >/dev/null 2>&1 \
      && ! rpm -q libva-intel-media-driver >/dev/null 2>&1; then
    MISSING+=(intel-media-driver)
  fi
  [[ -n "$INTEL_GPU_NAME" ]] && ! rpm -q libva-utils >/dev/null 2>&1 && MISSING+=(libva-utils)
  if (( ${#MISSING[@]} )); then
    say "Installing: ${MISSING[*]}"
    run sudo dnf install -y "${MISSING[@]}"
  else
    say "All packages already installed."
  fi
else
  warn "Unrecognized distro; install a C++ compiler, CMake, FFmpeg dev libs, SDL2, OpenGL and python3-venv yourself."
fi

if [[ "$GPU" == "amd" ]]; then
  NEED_GROUPS=()
  # $USER is unset under su without login, in containers and in some service shells; set -u would abort.
  ME="${USER:-$(id -un)}"
  for g in render video; do id -nG "$ME" | tr ' ' '\n' | grep -qx "$g" || NEED_GROUPS+=("$g"); done
  if (( ${#NEED_GROUPS[@]} )); then
    say "Adding $ME to GPU groups: ${NEED_GROUPS[*]} (log out and back in afterwards)"
    run sudo usermod -aG "$(IFS=,; echo "${NEED_GROUPS[*]}")" "$ME"
    GROUPS_CHANGED=1
  fi
fi

# ---------------------------------------------------------------------------------------------
# 2. Python environment
# ---------------------------------------------------------------------------------------------
step "2/7 Python environment (.venv, PyTorch $TORCH_INDEX)"
VENV="$REPO_ROOT/.venv"
PY="$VENV/bin/python"
[[ -x "$PY" ]] || run python3 -m venv "$VENV"

# pip unpacks wheels under $TMPDIR. Debian 13 and Fedora mount /tmp as a RAM-backed tmpfs (half of RAM),
# which the ~6 GB ROCm wheel overflows ("No space left on device"), so give pip disk-backed temp space.
PIP_TMP="${XDG_CACHE_HOME:-$HOME/.cache}/clearview/pip-tmp"
if (( ! DRY_RUN )); then
  mkdir -p "$PIP_TMP"
  export TMPDIR="$PIP_TMP"
  trap 'rm -rf "$PIP_TMP"' EXIT
fi

CURRENT_TORCH=""
[[ -x "$PY" ]] && CURRENT_TORCH="$("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null || true)"
if [[ "$CURRENT_TORCH" == *"+$TORCH_INDEX" ]]; then
  say "PyTorch $CURRENT_TORCH already installed."
else
  [[ -n "$CURRENT_TORCH" ]] && say "Replacing PyTorch $CURRENT_TORCH with the $TORCH_INDEX build."
  [[ "$TORCH_INDEX" == rocm* ]] && say "The ROCm PyTorch wheel is large (~6 GB); this download takes a while."
  run "$PY" -m pip install --upgrade pip
  run "$PY" -m pip install --force-reinstall torch torchvision --index-url "https://download.pytorch.org/whl/$TORCH_INDEX"
  if [[ "$GPU" != "nvidia" && -x "$PY" ]]; then
    # Leftover CUDA runtime wheels from a previous NVIDIA build are several GB and unused here.
    mapfile -t NV_PKGS < <("$PY" -m pip list --format=freeze 2>/dev/null | grep -E '^nvidia-' | cut -d= -f1 || true)
    (( ${#NV_PKGS[@]} )) && run "$PY" -m pip uninstall -y "${NV_PKGS[@]}"
  fi
fi
run "$PY" -m pip install -e ".[ml,dev]"
# The pretrained censor detectors run through ONNX Runtime's Python package. Step 6 installs the matching
# build for the native app; with --no-native install it here, or the CLI can't load the detector.
if (( ! DO_NATIVE )) && ! { [[ -x "$PY" ]] && "$PY" -c "import onnxruntime" 2>/dev/null; }; then
  case "$ORT_MODE" in
    cuda) run "$PY" -m pip install onnxruntime-gpu ;;
    rocm) run "$PY" -m pip install onnxruntime-rocm || run "$PY" -m pip install onnxruntime ;;
    *)    run "$PY" -m pip install onnxruntime ;;
  esac
fi

# ---------------------------------------------------------------------------------------------
# 3. Per-machine config
# ---------------------------------------------------------------------------------------------
step "3/7 Machine config (.clearview-env, configs/local.yaml)"
ENV_FILE="$REPO_ROOT/.clearview-env"
ENV_CONTENT="# Written by scripts/setup.sh for this machine: $GPU_DESC
export CLEARVIEW_CONFIG=\"$REPO_ROOT/configs/local.yaml\""
[[ -n "$HSA_OVERRIDE" ]] && ENV_CONTENT+="
export HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE"
[[ -n "$ROCR_DEVICES" ]] && ENV_CONTENT+="
export ROCR_VISIBLE_DEVICES=$ROCR_DEVICES"
# FAST find mode picks MIOpen kernels without benchmarking them. On Radeon iGPUs (e.g. 780M) the
# benchmarking reads back invalid timings and can abort the process mid-convolution; on discrete cards
# it costs 40-70 s per new tile shape for no steady-state gain (measured on an RX 7800 XT).
if [[ "$GPU" == "amd" ]]; then
  ENV_CONTENT+="
export MIOPEN_FIND_MODE=FAST"
fi
if (( DRY_RUN )); then
  printf '  + write %s:\n%s\n' "$ENV_FILE" "$(sed 's/^/      /' <<<"$ENV_CONTENT")"
else
  printf '%s\n' "$ENV_CONTENT" > "$ENV_FILE"
fi

# local.yaml is (re)generated after the model download so it can point at the weights.
# True if FFmpeg can encode with the given VA-API encoder on the render node the pipeline uses.
vaapi_encoder_works() {
  command -v ffmpeg >/dev/null 2>&1 || return 1
  ffmpeg -hide_banner -loglevel error -vaapi_device /dev/dri/renderD128 \
    -f lavfi -i testsrc=size=256x144:duration=0.2 -vf 'format=nv12,hwupload' -c:v "$1" -f null - \
    >/dev/null 2>&1
}

write_local_config() {
  local codec_override=""
  local preset_codec
  preset_codec="$(sed -nE 's/^[[:space:]]*codec:[[:space:]]*"?([A-Za-z0-9_]+)"?.*/\1/p' "$REPO_ROOT/$PRESET" | head -n1)"
  local upscaler_desc="Real-ESRGAN anime"
  [[ "$PRESET" == *intel_iris_xe_laptop* ]] && upscaler_desc="Real-ESRGAN anime video (compact, fast on CPU)"
  if [[ "$GPU" == "nvidia" ]]; then
    codec_override="hevc_nvenc"
  elif [[ "$preset_codec" == *_vaapi ]] && (( ! DRY_RUN )); then
    if vaapi_encoder_works "$preset_codec"; then
      say "Hardware video encoder $preset_codec works."
    else
      warn "Hardware encoder $preset_codec doesn't work here (missing VA-API driver?); using libx264."
      codec_override="libx264"
    fi
  fi
  if (( DRY_RUN )); then
    say "Would write configs/local.yaml from $PRESET (upscaler -> $upscaler_desc, inpainter -> big-LaMa, if downloaded${codec_override:+, codec $codec_override})"
    return
  fi
  "$PY" - "$REPO_ROOT" "$PRESET" "$codec_override" "$GPU_DESC" "$GPU" <<'PYEOF'
import sys
from pathlib import Path

import yaml

root, preset, codec, gpu_desc, gpu = Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:6]
compact = root / "checkpoints" / "realesr-animevideov3.pth"
use_compact = "intel_iris_xe_laptop" in preset.name and compact.is_file()
cfg = yaml.safe_load((root / preset).read_text(encoding="utf-8")) or {}
if gpu == "amd":
    # bfloat16 convolutions take a slow path in MIOpen on RDNA3: Real-ESRGAN ran 4x slower than float16
    # on an RX 7800 XT.
    cfg.setdefault("runtime", {})["dtype"] = "float16"
anime = root / "checkpoints" / "RealESRGAN_x4plus_anime_6B.pth"
if use_compact:
    # ~12x faster than the anime 6B model on a 4-core CPU; the 6B model stays available for stills.
    cfg.setdefault("upscaler", {})["spandrel_weights"] = str(compact)
elif anime.is_file():
    cfg.setdefault("upscaler", {})["spandrel_weights"] = str(anime)
# Pretrained censor detector: kitsumed's covers 2D/anime bars and mosaics, which is ClearView's main
# use; --detector lada / lada-fast switches to the live-action mosaic detectors per run.
if (root / "checkpoints" / "detectors" / "kitsumed_2d_censor_seg_fp16.onnx").is_file():
    cfg.setdefault("segmenter", {})["backend"] = "kitsumed"
lama = root / "checkpoints" / "big-lama.safetensors"
if lama.is_file():
    inp = cfg.setdefault("inpainter", {})
    inp["backend"] = "lama"
    inp["lama_weights"] = str(lama)
if codec:
    cfg.setdefault("video", {})["codec"] = codec
header = (
    f"# Generated by scripts/setup.sh from {preset} for: {gpu_desc}\n"
    "# Re-running setup overwrites this file; put lasting changes in the preset instead.\n"
    f"# Photo/camera footage: pass --spandrel-weights {root / 'checkpoints' / 'RealESRGAN_x4plus.pth'}\n"
)
if use_compact:
    header += f"# Sharper anime stills (slower, ~50 s per 720p frame on 4 cores): --spandrel-weights {anime}\n"
out = root / "configs" / "local.yaml"
out.write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print(f"[ClearView] Wrote {out}")
PYEOF
}

# ---------------------------------------------------------------------------------------------
# 4. Pretrained models
# ---------------------------------------------------------------------------------------------
step "4/7 Pretrained models"
if (( DO_MODELS )); then
  run "$REPO_ROOT/scripts/clearview-python.sh" "$REPO_ROOT/scripts/download_models.py" --verify
else
  say "Skipped (--no-models)."
fi
write_local_config

# ---------------------------------------------------------------------------------------------
# 5. ONNX export for the native app
# ---------------------------------------------------------------------------------------------
step "5/7 ONNX models for ClearView Native"
if (( DO_NATIVE )); then
  FP16=()
  [[ "$GPU" == "nvidia" ]] && FP16=(--fp16)
  run "$REPO_ROOT/scripts/clearview-python.sh" scripts/export_onnx.py --model all \
      --config configs/local.yaml --output-dir onnx_models "${FP16[@]}"
  PHOTO="$REPO_ROOT/checkpoints/RealESRGAN_x4plus.pth"
  if [[ -f "$PHOTO" ]] || (( DRY_RUN && DO_MODELS )); then
    run "$REPO_ROOT/scripts/clearview-python.sh" scripts/export_onnx.py --model upscaler \
        --config configs/local.yaml --spandrel-weights "$PHOTO" \
        --upscaler-name upscaler_4x_photo.onnx --output-dir onnx_models "${FP16[@]}"
  fi
else
  say "Skipped (--no-native)."
fi

# ---------------------------------------------------------------------------------------------
# 6. Native app
# ---------------------------------------------------------------------------------------------
step "6/7 ClearView Native (ONNX Runtime: $ORT_MODE)"
if (( DO_NATIVE )); then
  run bash "$REPO_ROOT/native/scripts/setup_onnxruntime.sh" "--$ORT_MODE"
else
  say "Skipped (--no-native)."
fi

# ---------------------------------------------------------------------------------------------
# 7. Commands, launcher and checks
# ---------------------------------------------------------------------------------------------
step "7/7 Commands & checks"
run bash "$REPO_ROOT/scripts/install_alias.sh"

if (( ! DRY_RUN )); then
  say "Checking PyTorch can use the GPU..."
  if ! "$REPO_ROOT/scripts/clearview-python.sh" - "$GPU" <<'PYEOF'
import sys

import torch

want = sys.argv[1]
ok = torch.cuda.is_available()
backend = "ROCm" if getattr(torch.version, "hip", None) else ("CUDA" if torch.version.cuda else "CPU")
print(f"[ClearView] torch {torch.__version__} ({backend}); GPU available: {ok}")
if ok:
    p = torch.cuda.get_device_properties(0)
    arch = getattr(p, "gcnArchName", "")
    print(f"[ClearView] Device 0: {p.name} {arch} {p.total_memory / 2**30:.1f} GiB")
    x = torch.randn(256, 256, device="cuda")
    print(f"[ClearView] Test matmul on GPU: OK (sum={float((x @ x).sum()):.1f})")
    # Convolutions go through cuDNN / MIOpen, a separate library that can fail where matmul works,
    # so exercise one in every precision the presets may use.
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        conv = torch.nn.Conv2d(3, 32, 3, padding=1).cuda().to(dt)
        y = conv(torch.rand(1, 3, 64, 64, device="cuda", dtype=dt))
        torch.cuda.synchronize()
        print(f"[ClearView] Test conv2d on GPU ({str(dt).removeprefix('torch.')}): OK")
sys.exit(0 if ok or want == "cpu" else 1)
PYEOF
  then
    warn "PyTorch can't use the GPU properly (see the error above), so GPU processing may fail or fall back to CPU."
    if [[ "$GPU" == "amd" ]]; then
      warn "If setup just added you to the render/video groups, log out and back in (or reboot), then run: clearview-test"
    fi
  fi
fi

step "Done"
say "Open a new terminal (or: source ~/.bashrc), then:"
say "  clearview                 # desktop app"
say "  clearview-test            # native self-test"
say "  clearview-cli -i in.mp4 -o out.mp4"
if [[ -n "${GROUPS_CHANGED:-}" ]]; then
  warn "You were added to the render/video groups: log out and back in before using the GPU."
fi
if [[ -f "$REPO_ROOT/checkpoints/detectors/kitsumed_2d_censor_seg_fp16.onnx" ]]; then
  say "Censor detection uses the pretrained kitsumed model (anime). For live-action footage pass --detector lada,"
  say "or pick Lada under Detector in the desktop app."
else
  say "The mosaic detector is untrained, so mark areas yourself (--mask, or the brush in the app); README section 4 covers training it."
fi
if [[ ! -f "$REPO_ROOT/checkpoints/big-lama.safetensors" ]]; then
  say "The inpainter is untrained too; see README section 4."
fi
