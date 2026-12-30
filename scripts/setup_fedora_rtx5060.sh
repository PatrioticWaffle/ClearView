#!/usr/bin/env bash
# Kept for existing instructions: scripts/setup.sh now detects Fedora + NVIDIA itself.
exec bash "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/setup.sh" "$@"
