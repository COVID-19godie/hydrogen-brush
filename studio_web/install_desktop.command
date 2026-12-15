#!/bin/zsh
set -eu
cd "${0:A:h}"
dest="$HOME/Desktop/氢画室管理台.app"
if [[ -e "$dest" || -L "$dest" ]]; then
  echo "桌面已有同名入口，未覆盖。"
  exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
app="$tmp/氢画室管理台.app"
mkdir "$tmp/Studio.iconset"
../.venv/bin/python - "$tmp/Studio.iconset" <<'PY'
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='chrome')
    page = browser.new_page()
    page.goto(Path('launcher.svg').resolve().as_uri())
    for side in (16,32,128,256,512):
        for scale in (1,2):
            size=side*scale
            page.set_viewport_size({'width':size,'height':size})
            page.evaluate("""s=>{const svg=document.documentElement;
              svg.setAttribute('width',s);svg.setAttribute('height',s)}""",size)
            suffix='@2x' if scale==2 else ''
            page.screenshot(path=Path(sys.argv[1])/f'icon_{side}x{side}{suffix}.png',omit_background=True)
    browser.close()
PY
iconutil -c icns "$tmp/Studio.iconset" -o "$tmp/Studio.icns"
osacompile -o "$app" <<OSA
on run
    try
        do shell script "/bin/zsh " & quoted form of "$PWD/launch.zsh"
    on error explanation
        display alert "氢画室管理台无法启动" message explanation as warning
    end try
end run
OSA
cp "$tmp/Studio.icns" "$app/Contents/Resources/applet.icns"
plutil -replace CFBundleIconFile -string applet.icns "$app/Contents/Info.plist"
plutil -replace CFBundleIdentifier -string local.hydrogenbrush.studio "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
mv -n "$app" "$dest"
[[ ! -e "$app" ]] || exit 1
chflags uchg "$dest"
echo "已安装并锁定 $dest"
