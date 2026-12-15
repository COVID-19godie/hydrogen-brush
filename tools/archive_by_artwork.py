#!/usr/bin/env python3
"""Smart artwork & model-fingerprint archiver.

1. Scans sessions/<owner>/<work>/ (skipping active sessions and test/empty dirs).
2. Clusters identical or visually similar copy works using multi-signal matching:
   - Signal 1: Reference source / Open-Oil manifest / reference.* perceptual hash (dHash)
   - Signal 2: Canonical artwork name normalization (e.g. monet_* -> monet_woman_with_parasol)
   - Signal 3: Output image perceptual hash (dHash) + RGB color histogram similarity
3. Organizes works into:
   archive/by_artwork/<artwork_key>/<ai_name>/<session_id>/
   preserving core artifacts (final outputs, .ora, trace.json, fingerprint.json, reference.*)
   while optionally pruning heavy regenerable intermediates.
4. Migrates legacy <ai_name>__<session_id> folders in archive/by_artwork/ into <ai_name>/<session_id>/
   and writes archive/by_artwork/index.json for the MacApp frontend.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "sessions"
ARCHIVE_ROOT = ROOT / "archive" / "by_artwork"
OPEN_OIL_MANIFEST = ROOT / "references" / "open_oil" / "manifest.json"

sys.path.insert(0, str(ROOT))
from engine.fingerprint import verify_painting  # noqa: E402

TEST_PREFIXES = ("brushtest", "test_", "probe", "gtest", "wc_test")
TEST_EXACT = {"test", "wc_test", "tmp"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".ora"}
PRUNE_DIRS = ("intermediate", "layers", "plans", "__pycache__")
PRUNE_FILES = ("with_guides.png", "checkpoint.png", "energy.npy")

ARTWORK_TITLES = {
    "monet_woman_with_parasol": "莫奈 · 撑伞的女人",
    "girl_with_pearl_earring": "维米尔 · 戴珍珠耳环的少女",
    "starry_night": "梵高 · 星月夜",
    "mona_lisa": "达芬奇 · 蒙娜丽莎",
    "yellow_house": "梵高 · 黄房子",
    "color_pencil_girl": "彩铅女孩",
    "wedding": "婚礼习作",
    "parthenon": "帕特农神庙",
    "incandescence": "炽光",
}


def _dir_size(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _latest_mtime(p: Path) -> float:
    latest = p.stat().st_mtime
    for f in p.rglob("*"):
        try:
            mt = f.stat().st_mtime
            if mt > latest:
                latest = mt
        except OSError:
            pass
    return latest


def _is_test_dir(name: str, work: Path) -> bool:
    low = name.lower()
    if low in TEST_EXACT or low.startswith(TEST_PREFIXES):
        return True
    has_media = any(
        f.is_file() and (f.suffix.lower() in IMAGE_EXTS or f.name in ("trace.json", "fingerprint.json", "finish.json"))
        for f in work.rglob("*")
    )
    return not has_media


def _open_image(path: Path) -> Image.Image | None:
    try:
        if path.suffix.lower() == ".ora":
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                member = "Thumbnails/thumbnail.png" if "Thumbnails/thumbnail.png" in names else (
                    "mergedimage.png" if "mergedimage.png" in names else ""
                )
                if not member:
                    return None
                return Image.open(io.BytesIO(z.read(member))).convert("RGB")
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def _image_signature(path: Path | None) -> tuple[int, list[float]] | None:
    if path is None or not path.is_file():
        return None
    im = _open_image(path)
    if im is None:
        return None
    try:
        # 9x8 grayscale dHash -> 64-bit integer
        gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        px = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
        bits = 0
        for row in range(8):
            base = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if px[base + col] > px[base + col + 1] else 0)

        # 4x4x4 RGB normalized histogram (64 bins)
        small = im.resize((64, 64), Image.Resampling.BILINEAR)
        hist = [0.0] * 64
        pixels = small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata()
        for r, g, b in pixels:
            idx = ((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)
            hist[idx] += 1.0
        total = float(sum(hist)) or 1.0
        hist = [v / total for v in hist]
        return bits, hist
    finally:
        im.close()


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _hist_sim(h1: list[float], h2: list[float]) -> float:
    return sum(min(a, b) for a, b in zip(h1, h2))


def _is_similar_sig(sig1: tuple[int, list[float]], sig2: tuple[int, list[float]], strict: bool = False) -> bool:
    dist = _hamming(sig1[0], sig2[0])
    sim = _hist_sim(sig1[1], sig2[1])
    if strict:
        return dist <= 6 or (dist <= 10 and sim >= 0.85)
    return dist <= 10 or (dist <= 16 and sim >= 0.78)


def _find_reference_file(work: Path) -> Path | None:
    for cand in ("reference.png", "reference.jpg", "reference.jpeg", "reference.webp", "reference_clean.png", "ref_crop.png"):
        p = work / cand
        if p.is_file():
            return p
    return None


def _find_preview_image(work: Path) -> Path | None:
    if not work.is_dir():
        return None
    final_dir = work / "final"
    if final_dir.is_dir():
        for name in ("final.png", "painting.png", "oil.png", "finish.png", "monet.png", "review.png"):
            p = final_dir / name
            if p.is_file():
                return p
        imgs = sorted(
            [f for f in final_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS],
            key=lambda f: (0 if f.suffix.lower() != ".ora" else 1, -f.stat().st_mtime),
        )
        if imgs:
            return imgs[0]
    inter_dir = work / "intermediate"
    if inter_dir.is_dir():
        imgs = sorted(
            [f for f in inter_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS],
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )
        if imgs:
            return imgs[0]
    imgs = sorted(
        [f for f in work.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("reference")],
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    return imgs[0] if imgs else None


def _canonical_name_key(work_name: str, ref_source: str, open_oil: list[dict]) -> tuple[str, bool]:
    """Return (artwork_key, is_strong_canonical_match)."""
    if ref_source:
        for item in open_oil:
            if item.get("file") and item["file"] in ref_source:
                return f"open_oil_{item['id']}", True
    raw = work_name.lower()
    if "pearl_earring" in raw:
        return "girl_with_pearl_earring", True
    if "starry_night" in raw:
        return "starry_night", True
    if "gioconda" in raw or "mona_lisa" in raw:
        return "mona_lisa", True
    if "yellow_house" in raw:
        return "yellow_house", True
    if "cp_girl" in raw or "color_pencil_girl" in raw:
        return "color_pencil_girl", True
    if "monet" in raw and "water_lil" not in raw and "sunrise" not in raw:
        return "monet_woman_with_parasol", True
    if "wedding" in raw:
        return "wedding", True
    if "parthenon" in raw:
        return "parthenon", True
    if "incandescence" in raw:
        return "incandescence", True

    s = raw
    for _ in range(3):
        s = re.sub(r"_(v\d+|\d{1,4}|copy|redo|study|studio|final|review|edges|replay|b|c)$", "", s)
        s = re.sub(r"(?<!_w)(?:\d+)$", "", s)
    return (s or raw), False


def _artwork_title(key: str, open_oil: list[dict]) -> str:
    if key in ARTWORK_TITLES:
        return ARTWORK_TITLES[key]
    if key.startswith("open_oil_"):
        oid = key[len("open_oil_"):]
        for item in open_oil:
            if str(item.get("id")) == oid:
                return item.get("title_zh") or item.get("title") or key
    return key.replace("_", " ").title()


def _migrate_legacy_archive(dry_run: bool = False) -> int:
    """Migrate legacy archive/by_artwork/<art>/<ai>__<session> -> <art>/<ai>/<session>."""
    if not ARCHIVE_ROOT.is_dir():
        return 0
    migrated = 0
    for art_dir in sorted(ARCHIVE_ROOT.iterdir()):
        if not art_dir.is_dir() or art_dir.name.startswith("."):
            continue
        for child in sorted(art_dir.iterdir()):
            if not child.is_dir() or "__" not in child.name:
                continue
            ai_name, sess_name = child.name.split("__", 1)
            ai_clean = re.sub(r"[^a-z0-9._-]+", "_", ai_name.strip().lower()) or "unknown"
            target = art_dir / ai_clean / sess_name
            if target.exists():
                continue
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(child), str(target))
            migrated += 1
    return migrated


def _copy_work_to_archive(work: Path, dest_dir: Path, keep_all_files: bool = False) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy final/ contents (images, .ora, trace.json, fingerprint.json, etc.)
    final_dir = work / "final"
    if final_dir.is_dir():
        dest_final = dest_dir / "final"
        dest_final.mkdir(parents=True, exist_ok=True)
        for item in final_dir.iterdir():
            if item.is_file() and item.name not in PRUNE_FILES:
                shutil.copy2(item, dest_final / item.name)

    # 2. Top-level core files (reference.*, trace.json, qa_history.json, .png/.ora)
    for item in work.iterdir():
        if not item.is_file() or item.name.startswith(".") or item.name in PRUNE_FILES:
            continue
        if (
            item.name.startswith("reference")
            or item.suffix.lower() in IMAGE_EXTS
            or item.suffix.lower() == ".md"
            or item.name
            in (
                "trace.json",
                "fingerprint.json",
                "qa_history.json",
                "qa_log.json",
                "finish.json",
                "tool_stats.json",
            )
        ):
            shutil.copy2(item, dest_dir / item.name)

    # 3. If no final image exists, preserve up to 3 latest intermediate images for preview
    has_final_img = any(
        f.is_file() and f.suffix.lower() in IMAGE_EXTS
        for f in (dest_dir / "final").glob("*")
    ) if (dest_dir / "final").is_dir() else False
    if not has_final_img and (work / "intermediate").is_dir():
        inter_imgs = sorted(
            [f for f in (work / "intermediate").iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS],
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        )[:3]
        if inter_imgs:
            dest_inter = dest_dir / "intermediate"
            dest_inter.mkdir(parents=True, exist_ok=True)
            for img in inter_imgs:
                shutil.copy2(img, dest_inter / img.name)

    if keep_all_files:
        for sub in ("intermediate", "layers", "plans"):
            src_sub = work / sub
            if src_sub.is_dir() and not (dest_dir / sub).exists():
                shutil.copytree(src_sub, dest_dir / sub, dirs_exist_ok=True)


def build_archive_index(open_oil: list[dict] | None = None) -> dict:
    """Scan archive/by_artwork/<artwork>/<ai>/<session>/ and write index.json."""
    if open_oil is None:
        open_oil = []
        if OPEN_OIL_MANIFEST.is_file():
            try:
                open_oil = json.loads(OPEN_OIL_MANIFEST.read_text(encoding="utf-8"))
            except Exception:
                open_oil = []

    if not ARCHIVE_ROOT.is_dir():
        return {"artworks": [], "records": []}

    artworks = []
    records = []

    for art_dir in sorted(ARCHIVE_ROOT.iterdir()):
        if not art_dir.is_dir() or art_dir.name.startswith("."):
            continue
        art_key = art_dir.name
        title = _artwork_title(art_key, open_oil)
        models_map: dict[str, list[dict]] = {}
        art_cover = ""
        latest_t = 0.0

        for ai_dir in sorted(art_dir.iterdir()):
            if not ai_dir.is_dir() or ai_dir.name.startswith("."):
                continue
            ai_name = ai_dir.name
            for sess_dir in sorted(ai_dir.iterdir()):
                if not sess_dir.is_dir() or sess_dir.name.startswith("."):
                    continue
                vp = verify_painting(sess_dir)
                auth_status = vp.get("status") or "unverified"
                work_kind = vp.get("kind") or ("legacy_trace" if auth_status == "legacy_trace" else "unverified")
                preview = _find_preview_image(sess_dir)
                cover_rel = str(preview.relative_to(ARCHIVE_ROOT)) if preview else ""
                report_file = next(
                    (sess_dir / cand for cand in ("README.md", "readme.md") if (sess_dir / cand).is_file()),
                    None,
                )
                report_rel = str(report_file.relative_to(ARCHIVE_ROOT)) if report_file else ""
                mtime = _latest_mtime(sess_dir)
                size_mb = round(_dir_size(sess_dir) / 1048576, 2)
                if mtime > latest_t:
                    latest_t = mtime
                if not art_cover and cover_rel:
                    art_cover = cover_rel

                entry = {
                    "id": f"arch:{art_key}/{ai_name}/{sess_dir.name}",
                    "artwork": art_key,
                    "title": title,
                    "ai": ai_name,
                    "session": sess_dir.name,
                    "auth_status": auth_status,
                    "work_kind": work_kind,
                    "stroke_events": int(vp.get("stroke_events") or 0),
                    "ref_source": vp.get("ref_source") or "",
                    "archive_dir": str(sess_dir.relative_to(ROOT)),
                    "cover": cover_rel,
                    "has_report": bool(report_rel),
                    "report_path": report_rel,
                    "size_mb": size_mb,
                    "mtime": mtime,
                }
                models_map.setdefault(ai_name, []).append(entry)
                records.append(entry)

        if models_map:
            total = sum(len(v) for v in models_map.values())
            artworks.append(
                {
                    "artwork": art_key,
                    "title": title,
                    "total_sessions": total,
                    "model_count": len(models_map),
                    "models": models_map,
                    "cover": art_cover,
                    "latest_mtime": latest_t,
                }
            )

    artworks.sort(key=lambda a: (-a["latest_mtime"], a["artwork"]))
    payload = {"artworks": artworks, "records": records, "updated_at": time.time()}
    (ARCHIVE_ROOT / "index.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _iter_session_works() -> list[tuple[str, Path]]:
    """Yield (owner_name, work_dir) from sessions/."""
    items: list[tuple[str, Path]] = []
    if not SESSIONS.is_dir():
        return items
    for owner in sorted(SESSIONS.iterdir()):
        if not owner.is_dir() or owner.name.startswith(".") or owner.is_symlink():
            continue
        # Handle flat work dir directly under sessions/ (e.g. sessions/open_oil_158244635)
        if any((owner / sub).is_dir() for sub in ("final", "intermediate", "layers")):
            items.append(("unknown", owner))
            continue
        for work in sorted(owner.iterdir()):
            if not work.is_dir() or work.name.startswith(".") or work.is_symlink():
                continue
            items.append((owner.name, work))
    return items


def archive_works(
    *,
    prune_sessions: bool = True,
    dry_run: bool = False,
    move_to_archive: bool = True,
    min_age_hours: float = 1.0,
    active_paths: list[Path] | None = None,
) -> dict:
    open_oil: list[dict] = []
    if OPEN_OIL_MANIFEST.is_file():
        try:
            open_oil = json.loads(OPEN_OIL_MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            open_oil = []

    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    migrated_legacy = _migrate_legacy_archive(dry_run=dry_run)

    # Seed reference & preview signature pools from existing archive
    ref_clusters: list[tuple[tuple[int, list[float]], str]] = []
    out_clusters: list[tuple[tuple[int, list[float]], str]] = []
    if ARCHIVE_ROOT.is_dir():
        for art_dir in sorted(ARCHIVE_ROOT.iterdir()):
            if not art_dir.is_dir() or art_dir.name.startswith("."):
                continue
            for ai_dir in sorted(art_dir.iterdir()):
                if not ai_dir.is_dir() or ai_dir.name.startswith("."):
                    continue
                for sess_dir in sorted(ai_dir.iterdir()):
                    if not sess_dir.is_dir() or sess_dir.name.startswith("."):
                        continue
                    ref_sig = _image_signature(_find_reference_file(sess_dir))
                    if ref_sig is not None:
                        ref_clusters.append((ref_sig, art_dir.name))
                    out_sig = _image_signature(_find_preview_image(sess_dir))
                    if out_sig is not None:
                        out_clusters.append((out_sig, art_dir.name))
                    break

    now = time.time()
    min_age_sec = max(0.0, min_age_hours) * 3600.0
    active_resolved = [p.resolve() for p in (active_paths or [])]

    processed = 0
    skipped_active = 0
    skipped_test = 0
    bytes_before = 0
    bytes_after = 0
    clusters_preview: dict[str, dict[str, list[str]]] = {}

    for owner_name, work in _iter_session_works():
        w_resolved = work.resolve()
        if any(w_resolved == a or w_resolved.is_relative_to(a) or a.is_relative_to(w_resolved) for a in active_resolved):
            skipped_active += 1
            continue
        if min_age_sec > 0 and (now - _latest_mtime(work)) < min_age_sec:
            skipped_active += 1
            continue
        if _is_test_dir(work.name, work):
            skipped_test += 1
            continue

        vp = verify_painting(work)
        ai_raw = (vp.get("ai_name") or owner_name).strip().lower()
        ai_name = re.sub(r"[^a-z0-9._-]+", "_", ai_raw) or "unknown"

        # Multi-signal artwork key resolution
        art_key = ""
        ref_file = _find_reference_file(work)
        ref_sig = _image_signature(ref_file)
        cand_key, is_strong = _canonical_name_key(work.name, vp.get("ref_source", ""), open_oil)

        if is_strong:
            art_key = cand_key
        elif ref_sig is not None:
            for existing_sig, existing_key in ref_clusters:
                if _is_similar_sig(ref_sig, existing_sig, strict=True):
                    art_key = existing_key
                    break

        out_sig = _image_signature(_find_preview_image(work))
        if not art_key and out_sig is not None:
            for existing_sig, existing_key in out_clusters:
                if _is_similar_sig(out_sig, existing_sig, strict=False):
                    art_key = existing_key
                    break

        if not art_key:
            art_key = cand_key

        if ref_sig is not None:
            ref_clusters.append((ref_sig, art_key))
        if out_sig is not None:
            out_clusters.append((out_sig, art_key))

        dest_dir = ARCHIVE_ROOT / art_key / ai_name / work.name
        if dest_dir.exists() and any(dest_dir.iterdir()):
            dest_dir = ARCHIVE_ROOT / art_key / ai_name / f"{work.name}_{int(_latest_mtime(work))}"

        orig_bytes = _dir_size(work)
        bytes_before += orig_bytes

        if not dry_run:
            _copy_work_to_archive(work, dest_dir, keep_all_files=not prune_sessions)
            if move_to_archive and dest_dir.is_dir() and any(dest_dir.iterdir()):
                shutil.rmtree(work, ignore_errors=True)

        after_bytes = _dir_size(dest_dir) if not dry_run else orig_bytes
        bytes_after += after_bytes
        processed += 1
        clusters_preview.setdefault(art_key, {}).setdefault(ai_name, []).append(work.name)

    if not dry_run:
        build_archive_index(open_oil)

    return {
        "processed": processed,
        "skipped_active": skipped_active,
        "skipped_test": skipped_test,
        "migrated_legacy": migrated_legacy,
        "clusters": clusters_preview,
        "sessions_mb_before": round(bytes_before / 1048576, 1),
        "archive_mb_after": round(bytes_after / 1048576, 1),
        "saved_mb": round(max(0, bytes_before - bytes_after) / 1048576, 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart archiver grouping similar artworks & model fingerprints")
    parser.add_argument("--no-prune", action="store_true", help="Keep all intermediate/layer files when archiving")
    parser.add_argument("--copy-only", action="store_true", help="Copy to archive/by_artwork without removing sessions/ dirs")
    parser.add_argument("--min-age-hours", type=float, default=1.0, help="Skip sessions modified within N hours (default: 1.0)")
    parser.add_argument("--dry-run", action="store_true", help="Preview clustering and archive plan without modifying files")
    args = parser.parse_args()
    summary = archive_works(
        prune_sessions=not args.no_prune,
        dry_run=args.dry_run,
        move_to_archive=not args.copy_only,
        min_age_hours=args.min_age_hours,
    )
    print("ARCHIVE_SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
