"""Content-addressed work archives. Never extract a ZIP member as a path."""

import gzip
import hashlib
import io
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

from artwork import index_work, role
from PIL import Image


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def image_signature(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.size, image.convert("RGBA").tobytes()


def webp(data):
    with Image.open(io.BytesIO(data)) as image:
        if (
            image.mode not in ("RGB", "RGBA")
            or image.info
            or getattr(image, "is_animated", False)
        ):
            return data
        buf = io.BytesIO()
        image.save(buf, "WEBP", lossless=True, exact=True)
        out = buf.getvalue()
    return (
        out
        if len(out) < len(data) and image_signature(out) == image_signature(data)
        else data
    )


def video_info(path):
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=45,
    )
    info = json.loads(r.stdout)
    streams = info["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        return None
    stream = streams[0]
    return stream["width"], stream["height"], float(info["format"]["duration"])


def transcode(path, original, crf):
    before = video_info(path)
    if not before or before[0] % 2 or before[1] % 2:
        return original
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "video.mp4"
        args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i"]
        subprocess.run(
            args
            + [
                str(path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(crf),
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
            timeout=1800,
            capture_output=True,
        )
        after = video_info(out)
        if not after or before[:2] != after[:2] or abs(before[2] - after[2]) > 0.12:
            raise ValueError("视频分辨率或时长校验失败")
        subprocess.run(
            args + [str(out), "-f", "null", "-"],
            check=True,
            timeout=1800,
            capture_output=True,
        )
        return out.read_bytes() if out.stat().st_size < len(original) else original


def category(name):
    kind = role(name)
    if kind == "延时摄影" and Path(name).name.lower() != "timelapse.mp4":
        return "其他"
    return {"分层工程": "工程", "笔触数据": "轨迹与记录", "日志数据": "轨迹与记录"}.get(
        kind, kind
    )


def omitted(kind, opts):
    if opts.mode == "full":
        return False
    if kind == "工程":
        return opts.mode == "final" or not opts.ora
    if kind == "延时摄影":
        return opts.mode == "final" and not opts.video
    return kind == "临时分析" or (
        opts.mode == "final" and kind in ("轨迹与记录", "过程图", "图层")
    )


def unique_keys(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError()
    return out


def pack_json(data, index, table):
    # Preserve every field and list position. Unknown JSON stays byte-for-byte intact.
    try:
        obj = json.loads(data, object_pairs_hook=unique_keys)
        if not isinstance(obj, dict):
            return None
        batches = [obj] + [
            e.get("args", {}) for e in obj.get("trace", []) if isinstance(e, dict)
        ]
        batches = [
            b
            for b in batches
            if isinstance(b, dict) and isinstance(b.get("strokes"), list)
        ]
        if not batches or not all(
            isinstance(s, dict) for b in batches for s in b["strokes"]
        ):
            return None
        canonical = digest(compact(obj))
        for batch in batches:
            ids = []
            for stroke in batch["strokes"]:
                key = compact(stroke)
                if key not in index:
                    index[key] = len(table)
                    table.append(key)
                ids.append(index[key])
            batch["strokes"] = ids
        return compact(obj), canonical
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return None


def unpack(z, dest=None):
    manifest = json.loads(z.read("manifest"))
    table = (
        json.loads(gzip.decompress(z.read("strokes")))
        if "strokes" in z.namelist()
        else []
    )
    if dest:
        for folder in manifest["dirs"]:
            target = (dest / folder).resolve()
            if not target.is_relative_to(dest):
                raise ValueError("目录越界")
            target.mkdir(parents=True, exist_ok=True)
    for item in manifest["entries"]:
        data = z.read(item["blob"])
        if item["codec"] in ("gzip", "strokes"):
            data = gzip.decompress(data)
        if item["codec"] == "strokes":
            obj = json.loads(data)
            for b in [obj] + [
                e.get("args", {}) for e in obj.get("trace", []) if isinstance(e, dict)
            ]:
                if isinstance(b, dict) and isinstance(b.get("strokes"), list):
                    b["strokes"] = [table[i] for i in b["strokes"]]
            data = compact(obj)
        if digest(data) != item["hash"]:
            raise ValueError("归档数据校验失败")
        if dest:
            target = (dest / item["path"]).resolve()
            if not target.is_relative_to(dest):
                raise ValueError("文件越界")
            if item["codec"] == "webp":
                with Image.open(io.BytesIO(data)) as im:
                    im.save(target, "PNG")
            else:
                with target.open("xb") as f:
                    f.write(data)
            if item["codec"] == "webp":
                if image_signature(target.read_bytes()) != image_signature(data):
                    raise ValueError("像素校验失败")
            elif digest(target.read_bytes()) != item["hash"]:
                raise ValueError("还原校验失败")
            target.chmod(item["permissions"] & 0o777)
            os.utime(target, ns=(item["time"], item["time"]))


def build(root, paths, target, opts):
    manifest = {
        "mode": opts.mode,
        "entries": [],
        "dirs": [],
        "removed": [],
        "changed": [],
    }
    index, table, written = {}, [], set()
    kinds = {name: category(name) for name in paths}
    for name in index_work(root, paths)["finals"]:
        kinds[name] = "成品"
    if opts.mode == "final" and "成品" not in kinds.values():
        raise ValueError("未识别到独立成品，不能仅留成品")
    with zipfile.ZipFile(target, "x") as z:
        for name in paths:
            p = root / name
            if p.is_dir():
                manifest["dirs"].append(name)
                continue
            kind = kinds[name]
            if omitted(kind, opts):
                manifest["removed"].append(name)
                continue
            st = p.stat()
            data = p.read_bytes()
            checksum = digest(data)
            codec = "raw"
            if p.suffix.lower() in (".json", ".jsonl"):
                packed = (
                    pack_json(data, index, table)
                    if opts.mode != "full" and kind == "轨迹与记录"
                    else None
                )
                if packed:
                    data, checksum = packed
                    codec = "strokes"
                    manifest["changed"].append(name + "（重排 JSON 格式）")
                else:
                    codec = "gzip"
                data = gzip.compress(data, compresslevel=3, mtime=0)
            elif opts.mode != "full" and kind == "延时摄影" and opts.crf:
                data = transcode(p, data, opts.crf)
                if digest(data) != checksum:
                    manifest["changed"].append(name + "（视频有损压缩）")
                    checksum = digest(data)
            elif (
                opts.mode == "lean" and kind == "过程图" and p.suffix.lower() == ".png"
            ):
                data = webp(data)
                if digest(data) != checksum:
                    checksum = digest(data)
                    codec = "webp"
                    manifest["changed"].append(
                        name + "（无损像素，恢复时重新编码 PNG）"
                    )
            blob = digest(data)
            if blob not in written:
                z.writestr(blob, data)
                written.add(blob)
            manifest["entries"].append(
                {
                    "path": name,
                    "blob": blob,
                    "codec": codec,
                    "hash": checksum,
                    "permissions": st.st_mode,
                    "time": st.st_mtime_ns,
                }
            )
        if table:
            z.writestr(
                "strokes",
                gzip.compress(b"[" + b",".join(table) + b"]", compresslevel=3, mtime=0),
            )
        z.writestr("manifest", compact(manifest))
    index.clear()
    table.clear()
    with zipfile.ZipFile(target) as z:
        unpack(z)
    return manifest
