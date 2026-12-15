#!/bin/zsh
cd "${0:A:h}/.."
export PYTHONPATH="$HOME/.cache/brush-web/libs"
[[ -d "$PYTHONPATH/qrcode" ]] || "$HOME/.local/bin/uv" pip install --target "$PYTHONPATH" qrcode || exit 1
export BRUSH_WEB_IP=$(ipconfig getifaddr en0 || echo 127.0.0.1)
exec .venv/bin/python studio_web/server.py
