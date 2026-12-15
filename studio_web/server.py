import io
import os
import secrets
import sqlite3
import subprocess
import threading
import zipfile
from functools import lru_cache
from pathlib import Path

import qrcode
import uvicorn
from activity import activity
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from gallery_api import install_gallery
from library import install
from task_api import install_tasks
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HOME = Path.home()
KEY = secrets.token_urlsafe(32)
IP = os.environ.get("BRUSH_WEB_IP", "127.0.0.1")
PORT = 8764
app = FastAPI(openapi_url=None)
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".ora"}
ALLOWED = IMAGES | {
    ".json",
    ".jsonl",
    ".txt",
    ".log",
    ".md",
    ".mp4",
    ".py",
    ".sh",
    ".csv",
    ".yaml",
    ".mov",
    ".npz",
}


@app.middleware("http")
async def guard(req: Request, call_next):
    local = req.client.host == "127.0.0.1" and req.url.hostname in (
        "127.0.0.1",
        "localhost",
    )
    req.state.local = local
    if req.method != "GET" and (
        req.headers.get("origin") != str(req.base_url).rstrip("/")
        or req.headers.get("x-studio") != "1"
    ):
        return Response(status_code=403)
    if req.url.hostname not in ("localhost", "127.0.0.1", IP):
        return Response(status_code=403)
    paired = secrets.compare_digest(
        req.cookies.get("studio", "").encode(), KEY.encode()
    )
    if req.url.path == "/pair":
        if not local:
            return Response(status_code=403)
    elif (
        req.url.path not in (
            "/",
            "/research",
            "/library.js",
            "/gallery.js",
            "/gallery.css",
            "/rd.js",
            "/rd.css",
        )
        and not req.url.path.startswith("/assets/")
        and not (local or paired)
    ):
        return Response(status_code=401)
    res = await call_next(req)
    res.headers["Cache-Control"] = "private, no-store"
    res.headers["X-Content-Type-Options"] = "nosniff"
    res.headers["X-Frame-Options"] = "DENY"
    return res


@app.get("/rd.js")
def rd_script():
    return FileResponse(HERE / "rd.js", media_type="text/javascript")


@app.get("/rd.css")
def rd_style():
    return FileResponse(HERE / "rd.css", media_type="text/css")


@app.get("/gallery.js")
def gallery_script():
    return FileResponse(HERE / "gallery.js", media_type="text/javascript")


@app.get("/gallery.css")
def gallery_style():
    return FileResponse(HERE / "gallery.css", media_type="text/css")


@app.get("/library.js")
def library_script():
    return FileResponse(HERE / "library.js", media_type="text/javascript")


@app.get("/assets/{asset_path:path}")
def dist_asset(asset_path: str):
    assets_dir = (HERE / "dist" / "assets").resolve()
    target = (assets_dir / asset_path).resolve()
    if not target.is_relative_to(assets_dir) or not target.is_file():
        raise HTTPException(404)
    return FileResponse(target)


@app.get("/research")
@app.get("/")
def page():
    dist_index = HERE / "dist" / "index.html"
    if dist_index.is_file():
        return FileResponse(dist_index, headers={"Cache-Control": "no-store"})
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/pair")
def pair():
    buf = io.BytesIO()
    qrcode.make(f"http://{IP}:{PORT}/#{KEY}").save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/agents")
def agents():
    running = subprocess.check_output(["ps", "-axo", "comm="], text=True).splitlines()
    sources = [
        ("Codex", "/MacOS/codex", ".codex/sessions", "rollout-*.jsonl"),
        (
            "Antigravity",
            "/MacOS/Antigravity",
            ".gemini/antigravity/conversations",
            "*.db*",
        ),
        (
            "MiniMax Code",
            "/MacOS/MiniMax Code",
            ".minimax/v2/sessions",
            "messages.jsonl",
        ),
        (
            "qcoder",
            "/MacOS/Qoder CN",
            ".qoder-cn",
            "*",
        ),
    ]
    result = []
    for name, binary, folder, pattern in sources:
        up = any(p.endswith(binary) for p in running)
        item = {"name": name, "up": up, "last": 0, "state": "任务未知", "messages": []}
        try:
            item.update(activity(name, up))
            if name == "Antigravity":
                item["last"] = max(
                    (
                        p.stat().st_mtime
                        for p in (HOME / folder).glob(pattern)
                        if not p.name.endswith("-shm")
                    ),
                    default=0,
                )
        except (
            sqlite3.Error,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            pass
        result.append(item)
    return result


drafts = {}


@app.get("/draft")
def read_draft(thread: str):
    return drafts.get(thread, "")


@app.post("/draft")
async def draft(req: Request):
    if (
        req.headers.get("origin") != str(req.base_url).rstrip("/")
        or req.headers.get("x-studio") != "1"
    ):
        raise HTTPException(403)
    payload = await req.json()
    key, text = payload["thread"], payload["text"]
    if (
        not isinstance(text, str)
        or len(text) > 4000
        or key not in {a.get("thread") for a in agents() if a.get("thread")}
    ):
        raise HTTPException(409)
    drafts[key] = text
    return True


def checked(path):
    if path.startswith("rel:"):
        rel_root = Path("/Users/zmg/Documents/brush_studio/sessions").resolve()
        p = (rel_root / path[4:]).resolve()
        if (
            p.is_relative_to(rel_root)
            and p != rel_root
            and not any(x.startswith(".") for x in p.relative_to(rel_root).parts)
            and p.is_file()
            and p.suffix.lower() in ALLOWED
        ):
            return p
        raise HTTPException(404)
    p = ROOT / path
    if (
        p.is_relative_to(ROOT)
        and p != ROOT
        and (
            p.relative_to(ROOT).parts[0] in ("sessions", "reference.png")
            or p.relative_to(ROOT).parts[:2] == ("references", "open_oil")
        )
        and not any(x.startswith(".") for x in p.relative_to(ROOT).parts)
        and p.resolve() == p
        and p.is_file()
        and p.suffix.lower() in ALLOWED
    ):
        return p
    raise HTTPException(404)


@app.get("/references/open-oil")
def open_oil_catalog():
    import json

    manifest = ROOT / "references" / "open_oil" / "manifest.json"
    if not manifest.is_file():
        return []
    try:
        return json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


@app.get("/files")
def files():
    result = []
    for folder, dirs, names in os.walk(ROOT / "sessions"):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for name in names:
            p = Path(folder) / name
            if (
                name.startswith(".")
                or p.suffix.lower() not in ALLOWED
                or p.is_symlink()
            ):
                continue
            try:
                st = p.stat()
                result.append([str(p.relative_to(ROOT)), st.st_mtime, st.st_size])
            except FileNotFoundError:
                continue
    ref = ROOT / "reference.png"
    if ref.is_file() and not ref.is_symlink():
        result.append([ref.name, ref.stat().st_mtime, ref.stat().st_size])
    return result


slots = threading.Semaphore(3)


@lru_cache(256)
def thumbnail(p, modified, large):
    with slots:
        src = p
        if p.suffix.lower() == ".ora":
            with zipfile.ZipFile(p) as z:
                member = (
                    "mergedimage.png"
                    if large or "Thumbnails/thumbnail.png" not in z.namelist()
                    else "Thumbnails/thumbnail.png"
                )
                if z.getinfo(member).file_size > 80000000:
                    raise HTTPException(413)
                src = io.BytesIO(z.read(member))
        with Image.open(src) as im:
            im.thumbnail((1800, 1800) if large else (440, 340))
            out = io.BytesIO()
            ImageOps.exif_transpose(im).save(out, "PNG" if large else "WEBP")
            return out.getvalue()


@app.get("/file")
def file(path: str, mode: str = "download"):
    p = checked(path)
    ext = p.suffix.lower()
    if mode == "thumb" or (mode == "view" and ext == ".ora"):
        if ext not in IMAGES:
            raise HTTPException(415)
        return Response(
            thumbnail(p, p.stat().st_mtime_ns, mode == "view"),
            media_type="image/png" if mode == "view" else "image/webp",
        )
    if mode == "view":
        if ext in IMAGES | {".mp4", ".mov"}:
            return FileResponse(p)
        with p.open("rb") as f:
            return Response(f.read(65536), media_type="text/plain")
    return FileResponse(p, filename=p.name)


library = install(app, ROOT / "sessions")
install_gallery(app, library, ALLOWED)
install_tasks(app)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0" if IP != "127.0.0.1" else IP,
        port=PORT,
        proxy_headers=False,
        access_log=False,
    )
