#!/bin/zsh
set -eu
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
cd "${0:A:h}"
url=http://127.0.0.1:8764/
log="$HOME/Library/Logs/HydrogenBrush-Studio.log"
ready() {
  curl -fsS --max-time 2 "${url}" 2>/dev/null | grep -q '<title>氢画室 · 工作台</title>'
}
if ! ready; then
  if /usr/sbin/lsof -nP -iTCP:8764 -sTCP:LISTEN -t >/dev/null 2>&1; then
    sleep 1
    ready || { echo '8764 端口已占用，未停止其他服务。' >&2; exit 1; }
  else
    mkdir -p "$HOME/Library/Logs"
    nohup ./start.command </dev/null >>"$log" 2>&1 &
    for i in {1..90}; do
      ready && break
      sleep 0.5
    done
    ready || { echo "工作台启动失败，请查看 $log" >&2; exit 1; }
  fi
fi
open "$url"
