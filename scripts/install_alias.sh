#!/usr/bin/env bash
# Install convenient shell aliases (`clearview`, `clearview-cli`, `clearview-queue`),
# a ~/.local/bin/clearview symlink, and a Linux desktop menu launcher.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER="$REPO_ROOT/scripts/clearview-launch.sh"
PYWRAP="$REPO_ROOT/scripts/clearview-python.sh"
chmod +x "$LAUNCHER" "$PYWRAP"

# 1. Symlink into ~/.local/bin so `clearview` works in scripts and new shells too
mkdir -p "$HOME/.local/bin"
ln -sf "$LAUNCHER" "$HOME/.local/bin/clearview"

# 2. Add shell aliases to ~/.bashrc and ~/.zshrc (if present)
ALIAS_BLOCK_START="# >>> ClearView aliases >>>"
ALIAS_BLOCK_END="# <<< ClearView aliases <<<"

read -r -d '' ALIAS_CONTENT <<EOF || true
$ALIAS_BLOCK_START
export PATH="\$HOME/.local/bin:\$PATH"
alias clearview='"$LAUNCHER"'
alias clearview-test='"$LAUNCHER" --self-test'
alias clearview-cli='"$PYWRAP" "$REPO_ROOT/scripts/run_pipeline.py"'
alias clearview-queue='"$PYWRAP" "$REPO_ROOT/scripts/run_queue.py"'
alias clearview-export-onnx='"$PYWRAP" "$REPO_ROOT/scripts/export_onnx.py"'
alias clearview-models='"$PYWRAP" "$REPO_ROOT/scripts/download_models.py"'
$ALIAS_BLOCK_END
EOF

install_into_rc() {
  local rc_file="$1"
  [[ -f "$rc_file" ]] || touch "$rc_file"
  # Remove any previous ClearView alias block before appending updated one
  if grep -qF "$ALIAS_BLOCK_START" "$rc_file"; then
    python3 - "$rc_file" "$ALIAS_BLOCK_START" "$ALIAS_BLOCK_END" <<'PYEOF'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
start, end = sys.argv[2], sys.argv[3]
lines = p.read_text(encoding="utf-8").splitlines()
out, skip = [], False
for line in lines:
    if line.strip() == start:
        skip = True
        continue
    if line.strip() == end:
        skip = False
        continue
    if not skip:
        out.append(line)
p.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
PYEOF
  fi
  printf "\n%s\n" "$ALIAS_CONTENT" >> "$rc_file"
  echo "[ClearView] Installed aliases into $rc_file"
}

install_into_rc "$HOME/.bashrc"
[[ -f "$HOME/.zshrc" ]] && install_into_rc "$HOME/.zshrc"

# 3. Install Linux Desktop Entry (GNOME / KDE application launcher on Debian & Fedora)
mkdir -p "$HOME/.local/share/applications"
cat <<EOF > "$HOME/.local/share/applications/clearview.desktop"
[Desktop Entry]
Type=Application
Name=ClearView
Comment=AI Video & Image Restorer, Inpainter, and Upscaler
Exec=$LAUNCHER %f
Terminal=false
Categories=AudioVideo;Video;Graphics;
StartupNotify=true
EOF

echo ""
echo "[ClearView] Alias installation complete!"
echo "Reload your current terminal once with:"
echo "  source ~/.bashrc"
echo ""
echo "Available commands from ANY folder:"
echo "  clearview                    # Launch native desktop app"
echo "  clearview video.mp4          # Open an image, video, or stream directly"
echo "  clearview-test               # Run diagnostic self-test"
echo "  clearview-cli -i in.png -o out.png   # uses this machine's config (configs/local.yaml)"
echo "  clearview-queue add ./folder -o ./outputs"
