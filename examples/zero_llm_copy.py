"""COPY-006: Zero-LLM full-canvas automatic oil copy baseline from blank canvas."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from engine.mypaint_canvas import MyPaintCanvas
from engine.oil_planner import plan


DEFAULT_PASSES: tuple[tuple[int, float, str, str], ...] = (
    (18, 0.25, "oil_flat", "01 ground"),
    (9, 0.35, "oil_flat", "02 form"),
    (5, 0.40, "oil_impasto", "03 detail"),
)


def _rgb_mae(ref: np.ndarray, img: np.ndarray) -> float:
    return round(float(cv2.absdiff(ref, img).mean()), 4)


def run_zero_llm_copy(
    reference: Path,
    out_dir: Path,
    *,
    max_dim: int = 384,
    budget: int = 180,
    seed: int = 2026,
    passes: tuple[tuple[int, float, str, str], ...] = DEFAULT_PASSES,
) -> dict[str, Any]:
    """Paint a full copy from a blank canvas with zero LLM/VLM requests."""
    if budget < 1:
        raise ValueError("budget must be >= 1")
    if max_dim < 32:
        raise ValueError("max_dim must be >= 32")

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(reference).convert("RGB")
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    ref = np.asarray(img)
    bg_color = tuple(int(v) for v in np.median(ref.reshape(-1, 3), axis=0))

    canvas = MyPaintCanvas(img.width, img.height, bg_color=bg_color, grain=0.0)
    canvas.oil_strength = 0.23
    try:
        before_img = np.asarray(canvas.render(include_guides=False))
        initial_mae = _rgb_mae(ref, before_img)
        cur_img = before_img
        cur_mae = initial_mae

        rng = np.random.default_rng(seed)
        trace_events: list[dict[str, Any]] = []
        pass_reports: list[dict[str, Any]] = []
        remaining = budget
        total_drawn = 0

        for idx, (brush_d, share, brush, layer) in enumerate(passes):
            if remaining <= 0:
                break
            pass_budget = remaining if idx == len(passes) - 1 else max(1, min(remaining, int(round(budget * share))))
            target = cv2.GaussianBlur(ref, (0, 0), max(0.5, brush_d * 0.16))
            strokes = plan(target, cur_img, brush_d, rng, pass_budget)
            if not strokes:
                pass_reports.append({"pass": idx, "layer": layer, "brush": brush, "size": brush_d, "planned": 0, "drawn": 0, "kept": False, "rgb_mae": cur_mae})
                continue
            for j, st in enumerate(strokes):
                st.update(seed=seed + idx * 1000 + j, paint_load=0.92, wetness=0.55)
                if brush == "oil_impasto":
                    st["thickness"] = 0.62

            drawn = canvas.draw_brush_strokes(layer, "detail", brush, strokes, capture_every=0)
            cand_img = np.asarray(canvas.render(include_guides=False))
            cand_mae = _rgb_mae(ref, cand_img)
            kept = cand_mae < cur_mae and drawn > 0
            if not kept and drawn > 0:
                canvas.undo(1)
            else:
                cur_img = cand_img
                cur_mae = cand_mae
                total_drawn += drawn
                remaining -= drawn
                trace_events.append(
                    {
                        "pass": idx,
                        "layer": layer,
                        "brush": brush,
                        "size": brush_d,
                        "count": drawn,
                        "strokes": strokes,
                        "rgb_mae_after": cur_mae,
                    }
                )
            canvas.timeline.clear()
            canvas._undo_stack.clear()
            pass_reports.append(
                {
                    "pass": idx,
                    "layer": layer,
                    "brush": brush,
                    "size": brush_d,
                    "planned": len(strokes),
                    "drawn": drawn,
                    "kept": bool(kept),
                    "rgb_mae": cur_mae,
                }
            )

        final_path = out_dir / "final.png"
        ora_path = out_dir / "project.ora"
        trace_path = out_dir / "trace.json"
        report_path = out_dir / "report.json"

        canvas.render(include_guides=False).save(final_path)
        canvas.export_ora(ora_path)
        elapsed_sec = round(time.monotonic() - t0, 4)

        trace_payload = {
            "schema": "zero_llm_copy_trace_v1",
            "llm_requests": 0,
            "width": img.width,
            "height": img.height,
            "seed": seed,
            "budget": budget,
            "total_drawn": total_drawn,
            "events": trace_events,
        }
        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False), encoding="utf-8")

        report = {
            "schema": "zero_llm_copy_v1",
            "llm_requests": 0,
            "reference": str(reference),
            "size": [img.width, img.height],
            "seed": seed,
            "budget": budget,
            "total_drawn": total_drawn,
            "elapsed_sec": elapsed_sec,
            "before": {"rgb_mae": initial_mae},
            "after": {"rgb_mae": cur_mae},
            "passes": pass_reports,
            "artifacts": {
                "final_png": str(final_path),
                "project_ora": str(ora_path),
                "trace_json": str(trace_path),
                "report_json": str(report_path),
            },
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        canvas.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--max-dim", type=int, default=384)
    p.add_argument("--budget", type=int, default=180)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    res = run_zero_llm_copy(args.reference, args.out_dir, max_dim=args.max_dim, budget=args.budget, seed=args.seed)
    print(json.dumps({"llm_requests": res["llm_requests"], "total_drawn": res["total_drawn"], "elapsed_sec": res["elapsed_sec"], "before": res["before"], "after": res["after"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
