#!/bin/zsh
set -eu
cd "${0:A:h}/.."

APP_NAME="氢画室"
DEST="/Applications/${APP_NAME}.app"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

BUNDLE="$TMP/${APP_NAME}.app"
mkdir -p "$BUNDLE/Contents/MacOS" "$BUNDLE/Contents/Resources"

# Generate app icon from launcher.svg
mkdir -p "$TMP/Studio.iconset"
../.venv/bin/python - "$TMP/Studio.iconset" <<'PY'
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page()
    page.goto(Path("launcher.svg").resolve().as_uri())
    for side in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            size = side * scale
            page.set_viewport_size({"width": size, "height": size})
            page.evaluate(
                "s => { const svg = document.documentElement; svg.setAttribute('width', s); svg.setAttribute('height', s); }",
                size,
            )
            suffix = "@2x" if scale == 2 else ""
            page.screenshot(
                path=str(Path(sys.argv[1]) / f"icon_{side}x{side}{suffix}.png"),
                omit_background=True,
            )
    browser.close()
PY
iconutil -c icns "$TMP/Studio.iconset" -o "$BUNDLE/Contents/Resources/AppIcon.icns"

# Compile native WKWebView binary
swiftc -O -framework Cocoa -framework WebKit macos_app/main.swift -o "$BUNDLE/Contents/MacOS/${APP_NAME}"

cat > "$BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>${APP_NAME}</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>local.hydrogenbrush.desktop</string>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
PLIST

codesign --force --sign - "$BUNDLE"
codesign --verify --strict "$BUNDLE"

rm -rf "$DEST"
mv "$BUNDLE" "$DEST"
echo "INSTALLED: $DEST"
