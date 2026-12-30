#!/usr/bin/env bash
# Run the repo's .venv Python with this machine's ClearView settings (.clearview-env) loaded.
# The Python aliases (clearview-cli, clearview-queue, ...) go through here so they get the same
# GPU overrides (e.g. HSA_OVERRIDE_GFX_VERSION on Radeon iGPUs) and default config as the GUI.
set -euo pipefail
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
# shellcheck source=/dev/null
[[ -f "$REPO_ROOT/.clearview-env" ]] && source "$REPO_ROOT/.clearview-env"
exec "$REPO_ROOT/.venv/bin/python" "$@"
