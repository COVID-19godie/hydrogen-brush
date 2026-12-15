"""Cryptographic HMAC-SHA256 + LSB blind watermark fingerprinting for Hydrogen Brush."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MAGIC = b"HB1\x00"
DEFAULT_KEY_PATH = (
    Path(__file__).resolve().parents[1] / "sessions" / ".studio-private" / "fingerprint.key"
)


def _load_or_create_key(key_path: Path = DEFAULT_KEY_PATH) -> bytes:
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.is_file():
        data = key_path.read_bytes()
        if len(data) >= 16:
            return data
    key = secrets.token_bytes(32)
    key_path.write_bytes(key)
    try:
        os.chmod(key_path, 0o600)
    except OSError:
        pass
    return key


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def embed_blind_watermark(img: Image.Image, payload_text: str) -> Image.Image:
    """Embed a length-prefixed payload into the LSB of RGB channels."""
    rgb = img.convert("RGB")
    arr = np.array(rgb, dtype=np.uint8)
    raw = payload_text.encode("utf-8")
    if len(raw) > 2048:
        raw = raw[:2048]
    packet = MAGIC + len(raw).to_bytes(2, "big") + raw
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
    flat = arr.reshape(-1)
    if len(bits) > len(flat):
        return rgb
    flat[: len(bits)] = (flat[: len(bits)] & 0xFE) | bits
    out = Image.fromarray(flat.reshape(arr.shape), mode="RGB")
    if img.mode == "RGBA":
        alpha = img.getchannel("A")
        out = out.convert("RGBA")
        out.putalpha(alpha)
    return out


def extract_blind_watermark(img: Image.Image) -> str | None:
    """Extract the LSB blind watermark payload if present."""
    arr = np.array(img.convert("RGB"), dtype=np.uint8).reshape(-1)
    header_bits = 48  # 4-byte magic + 2-byte length
    if len(arr) < header_bits:
        return None
    header = np.packbits(arr[:header_bits] & 1).tobytes()
    if header[:4] != MAGIC:
        return None
    length = int.from_bytes(header[4:6], "big")
    if length <= 0 or length > 2048:
        return None
    total_bits = header_bits + length * 8
    if len(arr) < total_bits:
        return None
    payload = np.packbits(arr[header_bits:total_bits] & 1).tobytes()
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError:
        return None


def sign_painting(
    *,
    session_id: str,
    ai_name: str,
    stroke_events: int,
    trace_events: int,
    final_img: Image.Image,
    trace_path: Path,
    finished_at: str,
    work_kind: str = "ai_original",
    ref_source: str = "",
    key_path: Path = DEFAULT_KEY_PATH,
) -> tuple[Image.Image, dict[str, Any]]:
    """Embed blind watermark into final_img and return (watermarked_img, signed_metadata)."""
    key = _load_or_create_key(key_path)
    trace_sha = sha256_file(trace_path) if trace_path.is_file() else ""
    base_msg = f"{work_kind}|{session_id}|{ai_name}|{stroke_events}|{trace_events}|{trace_sha}|{finished_at}"
    sig = hmac.new(key, base_msg.encode("utf-8"), hashlib.sha256).hexdigest()
    wm_payload = f"{work_kind}|{ai_name}|{stroke_events}|{sig[:16]}"
    watermarked = embed_blind_watermark(final_img, wm_payload)

    meta = {
        "version": 3,
        "engine": "hydrogen-brush",
        "kind": work_kind,
        "ref_source": ref_source,
        "ai_name": ai_name,
        "session_id": session_id,
        "trace_events": trace_events,
        "stroke_events": stroke_events,
        "trace_sha256": trace_sha,
        "finished_at": finished_at,
        "watermark": wm_payload,
        "hmac_sha256": sig,
        "authentic": trace_events > 0,
    }
    return watermarked, meta


def verify_painting(work_dir: Path, key_path: Path = DEFAULT_KEY_PATH) -> dict[str, Any]:
    """Verify a work directory's fingerprint and blind watermark.

    Returns dict with keys: status ('verified' | 'legacy_trace' | 'forged' | 'unverified'),
    ai_name, watermark.
    """
    fp_path = work_dir / "final" / "fingerprint.json"
    final_path = work_dir / "final" / "final.png"
    trace_path = work_dir / "final" / "trace.json"

    wm_data = None
    if final_path.is_file():
        try:
            with Image.open(final_path) as im:
                wm_data = extract_blind_watermark(im)
        except Exception:
            wm_data = None

    if fp_path.is_file():
        try:
            meta = json.loads(fp_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"status": "forged", "ai_name": "", "watermark": wm_data}

        ver = meta.get("version")
        if ver in (2, 3) and meta.get("hmac_sha256"):
            key = _load_or_create_key(key_path)
            trace_sha = sha256_file(trace_path) if trace_path.is_file() else ""
            if ver == 3:
                base_msg = (
                    f"{meta.get('kind', '')}|{meta.get('session_id', '')}|{meta.get('ai_name', '')}|"
                    f"{meta.get('stroke_events', 0)}|{meta.get('trace_events', 0)}|"
                    f"{trace_sha}|{meta.get('finished_at', '')}"
                )
            else:
                base_msg = (
                    f"{meta.get('session_id', '')}|{meta.get('ai_name', '')}|"
                    f"{meta.get('stroke_events', 0)}|{meta.get('trace_events', 0)}|"
                    f"{trace_sha}|{meta.get('finished_at', '')}"
                )
            expected = hmac.new(key, base_msg.encode("utf-8"), hashlib.sha256).hexdigest()
            kind = meta.get("kind") or ("engine_test" if meta.get("stroke_events", 0) == 0 else "ai_original")
            if not hmac.compare_digest(expected, str(meta.get("hmac_sha256", ""))):
                return {"status": "forged", "kind": kind, "ai_name": meta.get("ai_name", ""), "stroke_events": meta.get("stroke_events", 0), "ref_source": meta.get("ref_source", ""), "watermark": wm_data}
            if wm_data is not None and wm_data != meta.get("watermark"):
                return {"status": "forged", "kind": kind, "ai_name": meta.get("ai_name", ""), "stroke_events": meta.get("stroke_events", 0), "ref_source": meta.get("ref_source", ""), "watermark": wm_data}
            return {
                "status": "verified",
                "kind": kind,
                "ai_name": meta.get("ai_name", ""),
                "stroke_events": meta.get("stroke_events", 0),
                "ref_source": meta.get("ref_source", ""),
                "watermark": wm_data,
            }

        if meta.get("authentic"):
            return {"status": "legacy_trace", "kind": "legacy_trace", "ai_name": meta.get("ai_name", ""), "stroke_events": meta.get("stroke_events", 0), "ref_source": "", "watermark": wm_data}

    if trace_path.is_file() or (work_dir / "final" / "project.ora").is_file():
        return {"status": "legacy_trace", "kind": "legacy_trace", "ai_name": "", "stroke_events": 0, "ref_source": "", "watermark": wm_data}

    return {"status": "unverified", "kind": "unverified", "ai_name": "", "stroke_events": 0, "ref_source": "", "watermark": wm_data}
