"""Region trial preview/accept/rollback and plan-strokes routes."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
import numpy as np

from engine.mypaint_canvas import BRUSH_PRESETS, OIL_PRESETS, STYLE_PRESETS, MyPaintCanvas
from engine.qa_metrics import append_qa_history, compute_canvas_qa, mask_to_norm_bbox
from engine.style_loader import get_style_guide_path, get_style_preset_compat, list_styles
from engine.timelapse import export_timelapse_mp4
from engine.daemon_schemas import *  # noqa: F403
import engine.daemon_state as state
from engine.daemon_state import (
    DEFAULT_SESSIONS_ROOT,
    MEMORY_ONLY_INTERMEDIATES,
    SessionState,
    _CRITIQUE_CHECKLIST,
    _cancel_daemon_shutdown,
    _compute_session_qa,
    _get_session,
    _maybe_push_preview,
    _preview_load_dict,
    _prune_idle_sessions,
    _record,
    _schedule_daemon_shutdown,
    _selection_snapshot,
    sessions_map,
)

router = APIRouter()
def _trial_region(st: SessionState, req: TrialRegionReq) -> tuple[np.ndarray, str, tuple[float, float, float, float]]:
    """Resolve the trial region into a boolean mask plus a label and normalized bbox."""
    canvas = st.canvas
    bbox: tuple[float, float, float, float] | None = None
    if req.region_id is not None:
        rmask = canvas._region_masks.get(req.region_id)
        if rmask is None:
            raise HTTPException(status_code=404, detail=f"Region mask R{req.region_id} not found. Run analyze-ref first.")
        mask = (rmask[:, :, 0] if rmask.ndim == 3 else rmask) > 0.1
        source = "region_id"
    elif None not in (req.x0, req.y0, req.x1, req.y1):
        x0, y0, x1, y1 = (float(v) for v in (req.x0, req.y0, req.x1, req.y1))
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise HTTPException(status_code=400, detail="bbox must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1.")
        mask = np.zeros((canvas.height, canvas.width), dtype=bool)
        mask[int(round(y0 * canvas.height)):int(round(y1 * canvas.height)),
             int(round(x0 * canvas.width)):int(round(x1 * canvas.width))] = True
        source, bbox = "bbox", (x0, y0, x1, y1)
    elif canvas.selection_mask is not None:
        mask = canvas.selection_mask[:, :, 0] > 0.1
        source = "selection"
    else:
        raise HTTPException(status_code=400, detail="Provide region_id, a full bbox, or an active selection.")
    if not mask.any():
        raise HTTPException(status_code=400, detail="Trial region is empty.")
    return mask, source, bbox if bbox is not None else mask_to_norm_bbox(mask)


@router.post("/sessions/{sid}/trial_region")
def trial_region(sid: str, req: TrialRegionReq) -> dict[str, Any]:
    """Preview a region trial on a mirrored canvas, then accept or roll it back atomically."""
    from PIL import Image

    from engine.techniques import INDEX
    from engine.techniques.decision import GOALS
    from engine.techniques.quality import features, measure
    from engine.techniques.replay import scalar
    from engine.techniques.sequences import draw
    from engine.techniques.trial import compete, fingerprint, mirror

    st = _get_session(sid)
    pending = st.pending_trial

    if req.action == "rollback":
        if pending is None:
            raise HTTPException(status_code=400, detail="No pending trial. Run a preview first.")
        st.pending_trial = None
        unchanged = fingerprint(st.canvas) == pending["state"]
        _record(st, "trial_rollback", {"trial_id": pending["trial_id"], "unchanged": unchanged})
        return {
            "session_id": sid,
            "action": "rollback",
            "trial_id": pending["trial_id"],
            "rolled_back": True,
            "unchanged": unchanged,
            "preview_path": pending["preview_path"],
        }

    if req.action == "accept":
        if pending is None:
            raise HTTPException(status_code=400, detail="No pending trial. Run a preview first.")
        canvas = st.canvas
        def require_current_preview():
            if st.pending_trial is not pending or fingerprint(canvas) != pending["state"]:
                if st.pending_trial is pending:
                    st.pending_trial = None
                raise HTTPException(status_code=409, detail="Canvas changed. Run a new trial preview.")

        require_current_preview()
        staged = mirror(canvas)
        drawn = 0
        try:
            staged.timeline = list(canvas.timeline)
            staged.selection_mask = pending["mask"].astype(np.float32)[:, :, None]
            for command in pending["commands"]:
                count = draw(staged, pending["layer"], command["brush"], command["strokes"],
                             technique=pending["technique"], commit=True)
                if not count:
                    raise RuntimeError("replay drew nothing")
                drawn += count
            if drawn != pending["drawn"]:
                raise RuntimeError(f"replay drew {drawn} strokes, preview drew {pending['drawn']}")
            idx = staged._find_idx(pending["layer"])
            if idx < 0:
                raise RuntimeError("missing replay layer")
            require_current_preview()
            # Transfer only the painted layer. close() releases the displaced native
            # pointer, never the installed layer or any unrelated live layer.
            old = canvas._find_idx(pending["layer"])
            canvas._push_undo()
            if old < 0:
                canvas.layers.insert(idx, staged.layers.pop(idx))
            else:
                canvas.layers[old], staged.layers[idx] = staged.layers[idx], canvas.layers[old]
            canvas.active_layer = staged.active_layer
            canvas.timeline = staged.timeline
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Trial replay failed: {exc}") from exc
        finally:
            staged.close()
            if st.pending_trial is pending:
                st.pending_trial = None
        _record(st, "trial_accept", {"trial_id": pending["trial_id"], "layer": pending["layer"],
                                     "technique": pending["technique"], "drawn": drawn})
        _maybe_push_preview(st)
        return {
            "session_id": sid,
            "action": "accept",
            "trial_id": pending["trial_id"],
            "layer": pending["layer"],
            "technique": pending["technique"],
            "drawn": drawn,
            "committed": True,
        }

    if req.action != "preview":
        raise HTTPException(status_code=400, detail="action must be preview, accept or rollback.")
    if pending is not None:
        raise HTTPException(status_code=409, detail="A trial is already pending. Accept or roll it back first.")
    if st.canvas._ref_rgb is None:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    if not req.paths:
        raise HTTPException(status_code=400, detail="paths must contain at least one candidate stroke.")
    for path in req.paths:
        if not path.get("bezier") and len(path.get("points") or []) < 2:
            raise HTTPException(status_code=400, detail="Each path needs `points` with at least two points (or `bezier`).")
    unknown = [name for name in req.techniques if name != "flat" and name not in INDEX]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown technique(s): {', '.join(unknown)}. Choose from flat, {', '.join(INDEX)}.")
    if req.goal not in GOALS:
        raise HTTPException(status_code=400, detail=f"Unknown goal {req.goal!r}. Choose from {', '.join(GOALS)}.")

    mask, source, bbox = _trial_region(st, req)
    reference = st.canvas._ref_rgb
    before_state = fingerprint(st.canvas)
    trial = mirror(st.canvas)
    try:
        trial.selection_mask = mask.astype(np.float32)[:, :, None]
        before = np.asarray(trial.render())
        result, log = compete(trial, req.layer, req.paths, req.techniques, mask, reference, before,
                              retry=req.retry, goal=req.goal, expose_commands=True, painter_review=True)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        trial.close()

    commands = log.pop("commands", [])
    log = json.loads(json.dumps(log, default=scalar, allow_nan=False))
    target = features(reference)
    metrics = {"before": measure(target, before, mask), "after": measure(target, result, mask)}
    metrics["delta"] = {key: round(metrics["after"][key] - metrics["before"][key], 6) for key in metrics["before"]}

    st.trial_seq += 1
    trial_id = st.trial_seq
    out_path = (
        Path(f"/tmp/brush_preview/{sid}/trial_{trial_id:03d}.png")
        if MEMORY_ONLY_INTERMEDIATES
        else st.intermediate_dir / f"trial_{trial_id:03d}.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(out_path)
    keep = bool(log.get("keep"))
    # A recommendation never commits a stroke or vetoes a painter decision.
    pending_review = bool(commands and log["drawn"])
    if pending_review:
        st.pending_trial = {
            "trial_id": trial_id,
            "layer": req.layer,
            "technique": log.get("technique"),
            "drawn": log.get("drawn", 0),
            "commands": commands,
            "mask": mask,
            "state": before_state,
            "preview_path": str(out_path),
        }
    _record(st, "trial_preview", {"trial_id": trial_id, "layer": req.layer, "region": source, "bbox": list(bbox),
                                  "technique": log.get("technique"), "drawn": log.get("drawn", 0), "keep": keep})
    return {
        "session_id": sid,
        "action": "preview",
        "trial_id": trial_id,
        "preview_path": str(out_path),
        "layer": req.layer,
        "region": source,
        "bbox": list(bbox),
        "coverage": round(float(mask.mean()), 4),
        "technique": log.get("technique"),
        "drawn": log.get("drawn", 0),
        "keep": keep,
        "pending": pending_review,
        "recommendation": "keep" if keep else "review" if pending_review else "no_candidate",
        "review_reason": log.get("review_reason"),
        "metrics": metrics,
        "trials": log.get("trials", []),
    }




@router.post("/sessions/{sid}/plan_strokes")
def plan_strokes(sid: str, req: PlanStrokesReq) -> dict[str, Any]:
    """Generate executable non-stamp strokes for a region using oil technique planners."""
    from engine.techniques import INDEX
    from engine.techniques.decision import GOALS
    from engine.techniques.planners import plan_region
    from engine.techniques.replay import scalar

    st = _get_session(sid)
    if st.canvas._ref_rgb is None:
        raise HTTPException(status_code=400, detail="No reference image loaded. Call `reference` first.")
    if req.technique != "auto" and req.technique not in INDEX:
        raise HTTPException(status_code=400, detail=f"Unknown technique {req.technique!r}. Choose from auto, {', '.join(INDEX)}.")
    if req.goal not in GOALS:
        raise HTTPException(status_code=400, detail=f"Unknown goal {req.goal!r}. Choose from {', '.join(GOALS)}.")
    if req.budget < 1:
        raise HTTPException(status_code=400, detail="budget must be >= 1.")
    if req.size_px <= 0:
        raise HTTPException(status_code=400, detail="size_px must be > 0.")

    mask, source, bbox = _trial_region(st, req)
    before = np.asarray(st.canvas.render(include_guides=False))
    idx = st.canvas._find_idx(req.layer)
    film = st.canvas.layers[idx].oil if idx >= 0 else None

    planned = plan_region(
        req.technique,
        st.canvas._ref_rgb,
        before,
        mask,
        film=film,
        budget=req.budget,
        size_px=req.size_px,
        seed=req.seed,
        goal=req.goal,
    )
    strokes = json.loads(json.dumps(planned["strokes"], default=scalar, allow_nan=False))
    drawn = 0
    if req.apply and strokes:
        if idx < 0:
            st.canvas.create_layer(req.layer)
        drawn = st.canvas.draw_brush_strokes(
            req.layer,
            req.stage,
            planned["brush"],
            strokes,
            note=f"plan_strokes {planned['technique']} ({source})",
        )
        _record(
            st,
            "plan_strokes",
            {
                "layer": req.layer,
                "technique": planned["technique"],
                "brush": planned["brush"],
                "region": source,
                "bbox": list(bbox),
                "count": len(strokes),
                "applied": True,
                "drawn": drawn,
            },
        )
    else:
        _record(
            st,
            "plan_strokes",
            {
                "layer": req.layer,
                "technique": planned["technique"],
                "brush": planned["brush"],
                "region": source,
                "bbox": list(bbox),
                "count": len(strokes),
                "applied": False,
            },
        )

    return {
        "session_id": sid,
        "technique": planned["technique"],
        "brush": planned["brush"],
        "goal": req.goal,
        "region": source,
        "bbox": list(bbox),
        "count": len(strokes),
        "strokes": strokes,
        "applied": bool(req.apply),
        "drawn": drawn,
    }


