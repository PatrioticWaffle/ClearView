#!/usr/bin/env bash
# Automatically stage the ONNX Runtime C++ headers + shared libraries into
# native/third_party/onnxruntime/ and rebuild ClearView Native with HAVE_ONNXRUNTIME=1.
#
# Usage:
#   bash native/scripts/setup_onnxruntime.sh --cuda   # NVIDIA RTX (RTX 5060 / 40xx / 30xx via onnxruntime-gpu)
#   bash native/scripts/setup_onnxruntime.sh --rocm   # AMD Radeon (780M / RX 7000 / 9000 via onnxruntime-rocm)
#   bash native/scripts/setup_onnxruntime.sh --cpu    # CPU-only ONNX Runtime
#   bash native/scripts/setup_onnxruntime.sh --from-venv /path/to/.venv

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NATIVE_DIR="$REPO_ROOT/native"
ORT_ROOT="$NATIVE_DIR/third_party/onnxruntime"
VENV_DIR="$REPO_ROOT/.venv"
MODE="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda) MODE="cuda"; shift ;;
    --rocm) MODE="rocm"; shift ;;
    --cpu) MODE="cpu"; shift ;;
    --from-venv) VENV_DIR="$2"; MODE="existing"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--cuda | --rocm | --cpu | --from-venv /path/to/venv]"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ "$MODE" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    MODE="cuda"
  elif [[ -e /dev/kfd ]]; then
    MODE="rocm"
  else
    MODE="cpu"
  fi
  echo "[ClearView] Auto-detected GPU mode: $MODE"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[ClearView] Creating Python venv at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

# 1. Install the requested ONNX Runtime wheel into the venv if needed
if [[ "$MODE" == "cuda" ]]; then
  if ! "$PY" -c "import onnxruntime as ort; assert 'CUDAExecutionProvider' in ort.get_available_providers()" 2>/dev/null; then
    echo "[ClearView] Installing onnxruntime-gpu (CUDA / TensorRT) into $VENV_DIR..."
    "$PIP" uninstall -y onnxruntime onnxruntime-rocm >/dev/null 2>&1 || true
    "$PIP" install --upgrade onnxruntime-gpu
  fi
elif [[ "$MODE" == "rocm" ]]; then
  if ! "$PY" -c "import onnxruntime" 2>/dev/null; then
    echo "[ClearView] Installing onnxruntime-rocm into $VENV_DIR..."
    if ! "$PIP" install onnxruntime-rocm; then
      echo "[ClearView] onnxruntime-rocm wheel unavailable for this Python; falling back to CPU onnxruntime..."
      "$PIP" install onnxruntime
    fi
  fi
elif [[ "$MODE" == "cpu" ]]; then
  if ! "$PY" -c "import onnxruntime" 2>/dev/null; then
    echo "[ClearView] Installing CPU onnxruntime into $VENV_DIR..."
    "$PIP" install onnxruntime
  fi
else
  if ! "$PY" -c "import onnxruntime" 2>/dev/null; then
    echo "ERROR: onnxruntime is not installed in $VENV_DIR."
    exit 1
  fi
fi

# 2. Locate libonnxruntime.so* and exact version inside site-packages/onnxruntime/capi
read -r ORT_VER CAPI_DIR < <("$PY" -c "
import onnxruntime, pathlib, re
ver = re.match(r'^(\d+\.\d+\.\d+)', onnxruntime.__version__).group(1)
capi = pathlib.Path(onnxruntime.__file__).resolve().parent / 'capi'
print(ver, capi)
")

echo "[ClearView] Found ONNX Runtime v$ORT_VER at $CAPI_DIR"

mkdir -p "$ORT_ROOT/include" "$ORT_ROOT/lib"
rm -f "$ORT_ROOT/lib"/libonnxruntime*.so*

# Stage shared libraries (including CUDA/TensorRT/ROCm/MIGraphX provider libraries)
cp -av "$CAPI_DIR"/libonnxruntime*.so* "$ORT_ROOT/lib/"

# Ensure both unversioned linker symlink (libonnxruntime.so) and SONAME symlink (libonnxruntime.so.1) exist
REAL_SO="$(find "$ORT_ROOT/lib" -maxdepth 1 -name 'libonnxruntime.so.*' ! -name 'libonnxruntime.so.1' | sort -V | tail -n 1)"
if [[ -z "$REAL_SO" ]]; then
  echo "ERROR: Could not find libonnxruntime.so.* in $CAPI_DIR"
  exit 1
fi
REAL_SO_BASE="$(basename "$REAL_SO")"
ln -sf "$REAL_SO_BASE" "$ORT_ROOT/lib/libonnxruntime.so"
ln -sf "$REAL_SO_BASE" "$ORT_ROOT/lib/libonnxruntime.so.1"

# Symlink any pip-bundled NVIDIA CUDA/cuDNN/TensorRT or AMD ROCm/MIGraphX shared libraries into ORT_ROOT/lib
# so RPATH resolves GPU dependencies automatically without manual LD_LIBRARY_PATH hacks.
"$PY" - "$ORT_ROOT/lib" <<'PYEOF'
import pathlib, site, sys

lib_dir = pathlib.Path(sys.argv[1])
patterns = (
    "nvidia/*/lib/*.so*",
    "tensorrt_libs/*.so*",
    "onnxruntime_ep_migraphx/*.so*",
    "migraphx_libs/*.so*",
    "_rocm_sdk_*/lib/*.so*",
    "torch/lib/*.so*",
)
linked = 0
for sp in site.getsitepackages():
    sp_path = pathlib.Path(sp)
    for pat in patterns:
        for f in sp_path.glob(pat):
            dst = lib_dir / f.name
            if not dst.exists() and not dst.is_symlink():
                dst.symlink_to(f.resolve())
                linked += 1
if linked:
    print(f"[ClearView] Linked {linked} GPU runtime library file(s) from venv into {lib_dir}")
PYEOF

# 3. Fetch matching C/C++ headers from microsoft/onnxruntime for tag v$ORT_VER
TAG="v$ORT_VER"
BASE_URL="https://raw.githubusercontent.com/microsoft/onnxruntime/$TAG/include/onnxruntime/core/session"
if ! curl -fsI "$BASE_URL/onnxruntime_cxx_api.h" >/dev/null 2>&1; then
  echo "[ClearView] Tag $TAG not found on GitHub; trying main branch headers..."
  BASE_URL="https://raw.githubusercontent.com/microsoft/onnxruntime/main/include/onnxruntime/core/session"
fi

echo "[ClearView] Downloading matching ONNX Runtime C++ headers ($TAG)..."
"$PY" - "$BASE_URL" "$ORT_ROOT/include" <<'PYEOF'
import pathlib, re, sys, urllib.request

base_url = sys.argv[1].rstrip("/")
inc_dir = pathlib.Path(sys.argv[2])
inc_dir.mkdir(parents=True, exist_ok=True)

queue = ["onnxruntime_cxx_api.h", "onnxruntime_c_api.h"]
seen = set()

while queue:
    name = queue.pop(0)
    if name in seen:
        continue
    seen.add(name)
    url = f"{base_url}/{name}"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        continue
    out_file = inc_dir / name
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(text, encoding="utf-8")
    for inc in re.findall(r'#\s*include\s+"([^"]+\.h)"', text):
        if inc not in seen:
            queue.append(inc)

print(f"[ClearView] Downloaded {len(seen)} header(s) into {inc_dir}")
PYEOF

if [[ ! -s "$ORT_ROOT/include/onnxruntime_cxx_api.h" ]]; then
  echo "ERROR: Failed to download onnxruntime_cxx_api.h"
  exit 1
fi

# 4. Reconfigure and rebuild ClearView Native with HAVE_ONNXRUNTIME=1
echo "[ClearView] Rebuilding native/build/clearview with ONNX Runtime..."
cmake -S "$NATIVE_DIR" -B "$NATIVE_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="$ORT_ROOT"
cmake --build "$NATIVE_DIR/build" -j"$(nproc)"

echo ""
echo "[ClearView] Running native self-test..."
"$NATIVE_DIR/build/clearview" --self-test || true
