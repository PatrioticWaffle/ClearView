#!/usr/bin/env bash
# Smart launcher for ClearView Native that works from any current working directory
# and ensures .venv GPU libraries (CUDA / cuDNN / TensorRT / ROCm / MIGraphX) are on LD_LIBRARY_PATH.

set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
BIN="$REPO_ROOT/native/build/clearview"

# Per-machine settings written by scripts/setup.sh (GPU overrides, default config).
# shellcheck source=/dev/null
[[ -f "$REPO_ROOT/.clearview-env" ]] && source "$REPO_ROOT/.clearview-env"

if [[ ! -x "$BIN" ]]; then
  echo "[ClearView] Native binary not built yet at $BIN"
  echo "Building now..."
  bash "$REPO_ROOT/native/scripts/setup_onnxruntime.sh"
fi

# Collect GPU runtime library directories from .venv and /opt/rocm if present
EXTRA_LIB_DIRS=()
[[ -d "$REPO_ROOT/native/third_party/onnxruntime/lib" ]] && EXTRA_LIB_DIRS+=("$REPO_ROOT/native/third_party/onnxruntime/lib")
[[ -d "/opt/rocm/lib" ]] && EXTRA_LIB_DIRS+=("/opt/rocm/lib")

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  while IFS= read -r d; do
    [[ -n "$d" && -d "$d" ]] && EXTRA_LIB_DIRS+=("$d")
  done < <("$REPO_ROOT/.venv/bin/python" - <<'PYEOF'
import pathlib, site
for sp in site.getsitepackages():
    p = pathlib.Path(sp)
    for sub in ("onnxruntime/capi", "tensorrt_libs", "migraphx_libs", "onnxruntime_ep_migraphx", "torch/lib"):
        cand = p / sub
        if cand.is_dir():
            print(cand)
    for glob_pat in ("nvidia/*/lib", "_rocm_sdk_*/lib"):
        for cand in p.glob(glob_pat):
            if cand.is_dir():
                print(cand)
PYEOF
  )
fi

if [[ ${#EXTRA_LIB_DIRS[@]} -gt 0 ]]; then
  JOINED="$(IFS=:; echo "${EXTRA_LIB_DIRS[*]}")"
  export LD_LIBRARY_PATH="${JOINED}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$BIN" "$@"
