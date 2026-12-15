#!/usr/bin/env python3
"""Backfill v3 HMAC-SHA256 + LSB blind watermark fingerprints with work kind (ai_copy / ai_original / engine_test)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.fingerprint import sign_painting, verify_painting  # noqa: E402


def backfill(sessions_root: Path) -> dict[str, int]:
    counts = {"ai_copy": 0, "ai_original": 0, "engine_test": 0}
    for owner in sorted(sessions_root.iterdir()):
        if not owner.is_dir() or owner.name.startswith(".") or owner.is_symlink():
            continue
        for work in sorted(owner.iterdir()):
            if not work.is_dir() or work.name.startswith(".") or work.is_symlink():
                continue
            final_png = work / "final" / "final.png"
            if not final_png.is_file():
                continue
            trace_path = work / "final" / "trace.json"
            ora_path = work / "final" / "project.ora"
            if not trace_path.is_file() and not ora_path.is_file():
                continue

            trace_events = 0
            stroke_events = 0
            has_ref = False
            ref_source = ""
            if trace_path.is_file():
                try:
                    tdata = json.loads(trace_path.read_text(encoding="utf-8"))
                    tr = tdata.get("trace") or []
                    trace_events = len(tr)
                    stroke_actions = {
                        "stroke",
                        "hatch",
                        "dabs",
                        "wash",
                        "strands",
                        "smudge",
                        "technique",
                        "impasto",
                        "paint_underlay",
                        "batch_script",
                        "pt_paint",
                        "ink_wash",
                        "paint_watercolor_wash",
                    }
                    stroke_events = sum(1 for e in tr if e.get("action") in stroke_actions)
                    ref_ev = next((e for e in tr if e.get("action") == "reference"), None)
                    if ref_ev:
                        has_ref = True
                        ref_source = str((ref_ev.get("args") or {}).get("path", ""))
                    if any(e.get("action") == "mode" and (e.get("args") or {}).get("mode") == "copy" for e in tr):
                        has_ref = True
                except Exception:
                    trace_events = 1
            else:
                trace_events = 1

            if not has_ref:
                if "copy" in work.name.lower() or "study" in work.name.lower() or "pearl" in work.name.lower() or "yellow" in work.name.lower() or "starry" in work.name.lower():
                    has_ref = True
                elif any(work.glob("ref*")) or any(work.glob("compare*")):
                    has_ref = True

            work_kind = "engine_test" if stroke_events == 0 else ("ai_copy" if has_ref else "ai_original")

            ai_name = owner.name
            fp_old = work / "final" / "fingerprint.json"
            if fp_old.is_file():
                try:
                    old_meta = json.loads(fp_old.read_text(encoding="utf-8"))
                    if old_meta.get("ai_name"):
                        ai_name = str(old_meta["ai_name"])
                except Exception:
                    pass

            finished_at = time.strftime(
                "%Y-%m-%dT%H:%M:%S%z", time.localtime(final_png.stat().st_mtime)
            )
            with Image.open(final_png) as im:
                wm_img, meta = sign_painting(
                    session_id=work.name,
                    ai_name=ai_name,
                    stroke_events=stroke_events,
                    trace_events=max(1, trace_events),
                    final_img=im,
                    trace_path=trace_path,
                    finished_at=finished_at,
                    work_kind=work_kind,
                    ref_source=ref_source,
                )
            wm_img.save(final_png)
            fp_old.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            assert verify_painting(work).get("status") == "verified"
            counts[work_kind] += 1
    return counts


if __name__ == "__main__":
    print("BACKFILL_V3:", backfill(ROOT / "sessions"))
