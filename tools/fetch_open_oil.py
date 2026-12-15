#!/usr/bin/env python3
"""Fetch 20 distinct public-domain oil paintings from Wikimedia Commons, fingerprint them, and register parallel copy tasks."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "references" / "open_oil"
MANIFEST_PATH = OUT_DIR / "manifest.json"
KEY_PATH = ROOT / "sessions" / ".studio-private" / "fingerprint.key"

EXCLUDE_KEYWORDS = (
    "starry night",
    "yellow house",
    "pearl earring",
    "parasol",
    "mona lisa",
    "gioconda",
    "peasant wedding",
    "wheat field",
)

WIKI_API = (
    "https://commons.wikimedia.org/w/api.php"
    "?action=query"
    "&generator=search"
    "&gsrnamespace=6"
    "&gsrsearch=oil+on+canvas"
    "&gsrlimit=50"
    "&prop=imageinfo"
    "&iiprop=url|size"
    "&iiurlwidth=1024"
    "&format=json"
)


def _dhash(img: Image.Image, size: int = 8) -> str:
    gray = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = []
    for row in range(size):
        offset = row * (size + 1)
        for col in range(size):
            bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def _load_key() -> bytes:
    if KEY_PATH.is_file():
        return KEY_PATH.read_bytes()
    sys.path.insert(0, str(ROOT))
    from engine.fingerprint import _load_or_create_key

    return _load_or_create_key(KEY_PATH)


def fetch_20() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(WIKI_API, headers={"User-Agent": "HydrogenBrush/1.0 (https://github.com)"})
    with urllib.request.urlopen(req, timeout=20) as res:
        data = json.load(res)

    pages = list((data.get("query") or {}).get("pages", {}).values())
    key = _load_key()
    items = []
    seen_titles = set()

    for page in pages:
        if len(items) >= 20:
            break
        page_id = page.get("pageid")
        raw_title = (page.get("title") or "").removeprefix("File:")
        title = Path(raw_title).stem.replace("_", " ").strip()
        if not title or title.lower() in seen_titles:
            continue
        if any(k in title.lower() for k in EXCLUDE_KEYWORDS):
            continue
        info_list = page.get("imageinfo") or []
        if not info_list:
            continue
        info = info_list[0]
        img_url = info.get("thumburl") or info.get("url") or ""
        if not img_url or not urllib.parse.urlparse(img_url).path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        try:
            img_req = urllib.request.Request(img_url, headers={"User-Agent": "HydrogenBrush/1.0 (https://github.com)"})
            with urllib.request.urlopen(img_req, timeout=25) as r:
                raw = r.read()
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > 1280:
                    rgb.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or f"wiki_{page_id}"
                fname = f"{page_id}_{slug}.jpg"
                fpath = OUT_DIR / fname
                rgb.save(fpath, "JPEG", quality=92)
                dhash = _dhash(rgb)
                w, h = rgb.size
        except Exception as exc:
            print(f"Skip {page_id}: {exc}")
            continue

        sha256 = hashlib.sha256(fpath.read_bytes()).hexdigest()
        sig = hmac.new(key, f"REF|{page_id}|{sha256}|{dhash}".encode(), hashlib.sha256).hexdigest()
        seen_titles.add(title.lower())
        items.append(
            {
                "id": page_id,
                "title": title,
                "artist": "National Gallery Public Domain",
                "date": "",
                "medium": "Oil on canvas",
                "license": "Public Domain (Wikimedia Commons)",
                "file": f"references/open_oil/{fname}",
                "width": w,
                "height": h,
                "sha256": sha256,
                "dhash": dhash,
                "hmac_sha256": sig,
            }
        )
        print(f"[{len(items)}/20] {page_id} - {title} ({w}x{h})")

    MANIFEST_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


def register_tasks(items: list[dict]) -> int:
    sys.path.insert(0, str(ROOT / "studio_web"))
    from tasks import Board

    b = Board()
    existing_titles = {t["title"] for t in b.snapshot()["tasks"]}
    created = 0
    for item in items:
        task_title = f"并行临摹 · {item['title'][:36]}"
        if task_title in existing_titles:
            continue
        b.change(
            {
                "action": "create",
                "module": "COPY",
                "priority": "P1",
                "phase": 0,
                "title": task_title,
                "goal": f"使用画室真实笔触临摹开源油画《{item['title']}》，参考图：{item['file']}（SHA256 前缀 {item['sha256'][:12]}）。",
                "acceptance": "生成 final.png、timelapse.mp4、project.ora 与已验签的 fingerprint.json，并记录 qa-log。",
                "scope": [f"sessions/open_oil_{item['id']}"],
                "forbidden": "engine/, studio_web/",
                "depends": [],
            },
            worker=False,
        )
        created += 1
    return created


if __name__ == "__main__":
    paintings = fetch_20()
    n = register_tasks(paintings)
    print(f"DONE: {len(paintings)} paintings fingerprinted, {n} COPY tasks created.")
