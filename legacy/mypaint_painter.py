from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from PIL import Image

from engine.mypaint_canvas import BRUSH_PRESETS, MyPaintCanvas
from engine.timelapse import export_timelapse_mp4

SYSTEM_INSTRUCTION = """You are a master traditional & digital painter using MyPaint (libmypaint physical brush engine).
Canvas coordinates are normalized [0.0, 1.0] x [0.0, 1.0] (top-left (0,0), bottom-right (1,1)).

NO FLAT VECTOR POLYGONS EXIST HERE. You paint with REAL physical brushes that have bristle texture, dry-brush streaks (飞白), ink tooth, watercolor wash, and pigment blending:
- Lineart & Sketching: `pencil` (2B pencil), `charcoal`, `calligraphy` (expressive brush pen), `textured_ink` (organic toothed ink), `pointy_ink` (tapered fine line).
- Washes & Painting: `watercolor` (watery flat brush), `dry_brush` (dry bristle streaks / 飞白), `blend_paint` (painterly color mixing), `smudge_paint` (pushing/softening wet pigment), `blending_knife`, `wet_knife`.
- Texture & Nature: `impressionism` (broken painterly dabs), `imp_details`, `fan_brush` (foliage/clouds/texture), `long_grass`, `short_grass`, `ink_blot` (organic ink splatter).
- Erase: `eraser`.

MANDATORY HUMAN ARTIST WORKFLOW:
1. `init_canvas`: Set width, height, and paper/base RGB color.
2. `draw_guides`: Draw TRUE construction lines on `construction` layer (horizon, perspective rays, proportion boxes/ellipses). Hidden in final artwork.
3. **Rough Sketch (`rough_sketch`)**: Create `rough_sketch` and sketch loosely with `pencil` or `charcoal`.
4. **Clean Lineart (`clean_lineart`)**: Create `clean_lineart` ABOVE `rough_sketch` and draw expressive, varied-weight linework with `textured_ink`, `pointy_ink`, or `calligraphy`. Then hide `rough_sketch` (`set_layer_props(layer="rough_sketch", visible=false)`).
5. **Painterly Coloring UNDER `clean_lineart`**:
   - Create named layers using `below_layer="clean_lineart"` (e.g. `sky_wash`, `mountains`, `water`, `subject_base`, `subject_shadow`).
   - Use `draw_wash_gradient` for soft sky/mist atmospheric washes, and overlap multiple strokes of `watercolor`, `dry_brush`, `blend_paint`, `impressionism`, `fan_brush`, `smudge_paint` with shifting hues & values (NEVER flat single-color fills!).
   - Use `mix_mode="multiply"` + `has_clipping=true` for shadows, and `above_layer="clean_lineart"` + `mix_mode="screen"`/`"overlay"` for moonlight, rim light, and glow.
6. **Critique & Zoom (`inspect_canvas` & `inspect_region`)**:
   - Inspect after lineart, after base washes, and zoom into key focal areas with `inspect_region` to refine faces, hands, details, and textures.
7. `finish_painting`: Hide `construction` and `rough_sketch` and finalize.

IMPORTANT:
- Write every `note` in concise Chinese (15-35 chars) for the time-lapse captions!
- Batch multiple tool calls per turn (e.g. `create_layer` + `draw_brush_strokes` together) and batch 8-30 strokes per `draw_brush_strokes` call."""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "init_canvas",
        "description": "Initialize MyPaint canvas with width, height, and paper background RGB.",
        "parameters": {
            "type": "object",
            "properties": {
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "bg_color": {"type": "array", "items": {"type": "integer"}},
                "note": {"type": "string"},
            },
            "required": ["note"],
        },
    },
    {
        "type": "function",
        "name": "list_layers",
        "description": "List all layers and their properties.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "create_layer",
        "description": "Create or update a named layer.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "below_layer": {"type": "string"},
                "above_layer": {"type": "string"},
                "mix_mode": {"type": "string", "enum": ["normal", "multiply", "screen", "overlay", "darken", "lighten"]},
                "opacity": {"type": "number"},
                "has_clipping": {"type": "boolean"},
                "note": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "type": "function",
        "name": "set_layer_props",
        "description": "Update layer visibility, opacity, mix_mode, or clipping.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "visible": {"type": "boolean"},
                "opacity": {"type": "number"},
                "mix_mode": {"type": "string"},
                "has_clipping": {"type": "boolean"},
                "note": {"type": "string"},
            },
            "required": ["layer"],
        },
    },
    {
        "type": "function",
        "name": "clear_layer",
        "description": "Clear all pixels on a layer.",
        "parameters": {
            "type": "object",
            "properties": {"layer": {"type": "string"}, "note": {"type": "string"}},
            "required": ["layer", "note"],
        },
    },
    {
        "type": "function",
        "name": "draw_guides",
        "description": "Draw construction guide lines on the top 'construction' layer.",
        "parameters": {
            "type": "object",
            "properties": {
                "guides": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["horizon", "line", "rect", "ellipse"]},
                            "y": {"type": "number"},
                            "x": {"type": "number"},
                            "w": {"type": "number"},
                            "h": {"type": "number"},
                            "x0": {"type": "number"},
                            "y0": {"type": "number"},
                            "x1": {"type": "number"},
                            "y1": {"type": "number"},
                            "color": {"type": "array", "items": {"type": "integer"}},
                        },
                        "required": ["type"],
                    },
                },
                "note": {"type": "string"},
            },
            "required": ["guides", "note"],
        },
    },
    {
        "type": "function",
        "name": "draw_wash_gradient",
        "description": "Draw a soft linear or radial atmospheric wash gradient on a layer.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "stage": {"type": "string"},
                "x0": {"type": "number"},
                "y0": {"type": "number"},
                "x1": {"type": "number"},
                "y1": {"type": "number"},
                "color0": {"type": "array", "items": {"type": "integer"}},
                "color1": {"type": "array", "items": {"type": "integer"}},
                "alpha0": {"type": "number"},
                "alpha1": {"type": "number"},
                "radial": {"type": "boolean"},
                "note": {"type": "string"},
            },
            "required": ["layer", "stage", "x0", "y0", "x1", "y1", "color0", "color1", "note"],
        },
    },
    {
        "type": "function",
        "name": "draw_brush_strokes",
        "description": "Paint physical MyPaint brush strokes on a layer.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "stage": {
                    "type": "string",
                    "enum": ["sketch", "lineart", "base_color", "midground", "foreground", "shading", "refine"],
                },
                "brush_type": {"type": "string", "enum": list(BRUSH_PRESETS.keys())},
                "color": {"type": "array", "items": {"type": "integer"}},
                "size_px": {"type": "number", "description": "Brush diameter in pixels (e.g. 4 for fine ink, 30-90 for broad wash)."},
                "opacity": {"type": "number", "description": "0.0 to 1.0"},
                "strokes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "color": {"type": "array", "items": {"type": "integer"}},
                            "size_px": {"type": "number"},
                            "opacity": {"type": "number"},
                            "points": {
                                "type": "array",
                                "items": {"type": "array", "items": {"type": "number"}},
                            },
                            "bezier": {
                                "type": "object",
                                "properties": {
                                    "x0": {"type": "number"},
                                    "y0": {"type": "number"},
                                    "cx": {"type": "number"},
                                    "cy": {"type": "number"},
                                    "x1": {"type": "number"},
                                    "y1": {"type": "number"},
                                },
                                "required": ["x0", "y0", "cx", "cy", "x1", "y1"],
                            },
                        },
                    },
                },
                "note": {"type": "string"},
            },
            "required": ["layer", "stage", "brush_type", "strokes", "note"],
        },
    },
    {
        "type": "function",
        "name": "inspect_canvas",
        "description": "Inspect the full rendered canvas.",
        "parameters": {
            "type": "object",
            "properties": {"include_guides": {"type": "boolean"}, "note": {"type": "string"}},
        },
    },
    {
        "type": "function",
        "name": "inspect_region",
        "description": "Zoom into a normalized bounding box [x0, y0, x1, y1] to inspect and refine details.",
        "parameters": {
            "type": "object",
            "properties": {
                "x0": {"type": "number"},
                "y0": {"type": "number"},
                "x1": {"type": "number"},
                "y1": {"type": "number"},
                "include_guides": {"type": "boolean"},
                "note": {"type": "string"},
            },
            "required": ["x0", "y0", "x1", "y1"],
        },
    },
    {
        "type": "function",
        "name": "undo_last",
        "description": "Undo last N operations.",
        "parameters": {
            "type": "object",
            "properties": {"count": {"type": "integer"}, "note": {"type": "string"}},
        },
    },
    {
        "type": "function",
        "name": "finish_painting",
        "description": "Hide guides/sketch and finalize the painting.",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]

PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (0.30, 2.50),
    "gemini-4-argon": (0.50, 3.00),
    "gemini-4-neon": (1.25, 10.00),
    "gemini-4-carbon": (2.50, 15.00),
}


def _extract_usage(interaction: Any, model: str) -> dict[str, Any]:
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "est_usd": 0.0}
    inp = int(getattr(usage, "total_input_tokens", 0) or getattr(usage, "input_tokens", 0) or 0)
    out = int(getattr(usage, "total_output_tokens", 0) or getattr(usage, "output_tokens", 0) or 0)
    tot = int(getattr(usage, "total_tokens", 0) or (inp + out))
    in_price, out_price = PRICE_PER_1M.get(model, (0.50, 3.00))
    est_usd = (inp / 1_000_000.0) * in_price + (out / 1_000_000.0) * out_price
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot, "est_usd": round(est_usd, 6)}


def _encode_pil_b64(img: Image.Image, max_dim: int = 768) -> str:
    if max(img.size) > max_dim:
        img = img.copy()
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_mypaint_painting(
    prompt: str,
    output_dir: str | Path,
    model: str = "gemini-4-hydrogen",
    ref_image_path: str | Path | None = None,
    width: int = 900,
    height: int = 1200,
    max_turns: int = 35,
    fps: int = 6,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client()

    canvas: MyPaintCanvas | None = None
    try:
        initial_input: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"请使用 MyPaint 物理笔刷画板创作：{prompt}\n"
                    "请充分利用真实笔刷（如 `textured_ink` / `dry_brush` / `watercolor` / `blend_paint` / `smudge_paint` / `impressionism` / `fan_brush`），"
                    "禁止平涂色块感，用叠加笔触、飞白、水墨/水彩晕染和局部放大精修来呈现真实手绘质感。"
                ),
            }
        ]
        if ref_image_path is not None:
            ref_img = Image.open(ref_image_path).convert("RGB")
            initial_input.append({"type": "text", "text": "参考图如下："})
            initial_input.append({"type": "image", "data": _encode_pil_b64(ref_img), "mime_type": "image/png"})

        interaction = client.interactions.create(
            model=model,
            system_instruction=SYSTEM_INSTRUCTION,
            input=initial_input,
            tools=TOOLS,
        )

        finished = False
        summary = ""
        turn = 0
        trace_log: list[dict[str, Any]] = []
        total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "est_usd": 0.0}

        while turn < max_turns and not finished:
            turn += 1
            u = _extract_usage(interaction, model)
            total_usage["input_tokens"] += u["input_tokens"]
            total_usage["output_tokens"] += u["output_tokens"]
            total_usage["total_tokens"] += u["total_tokens"]
            total_usage["est_usd"] = round(total_usage["est_usd"] + u["est_usd"], 6)
            print(
                f"[Turn {turn}] usage: in={u['input_tokens']} out={u['output_tokens']} "
                f"(cum ${total_usage['est_usd']:.4f})"
            )

            steps = getattr(interaction, "steps", None) or []
            function_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]
            if not function_calls:
                break

            tool_results: list[dict[str, Any]] = []
            for fc in function_calls:
                name = fc.name
                call_id = fc.id
                args = dict(fc.arguments or {})
                note = args.get("note") or args.get("summary") or args.get("name") or args.get("layer") or ""
                print(f"  -> {name}({note})")

                try:
                    if name == "init_canvas":
                        if canvas is not None:
                            canvas.close()
                        bg = tuple(args.get("bg_color") or [244, 240, 232])
                        canvas = MyPaintCanvas(
                            width=int(args.get("width", width)),
                            height=int(args.get("height", height)),
                            bg_color=(int(bg[0]), int(bg[1]), int(bg[2])),
                        )
                        canvas.capture_frame("setup", "background", args.get("note", "初始化画布"))
                        payload: Any = json.dumps({"width": canvas.width, "height": canvas.height, "layers": canvas.list_layers()})
                    else:
                        if canvas is None:
                            canvas = MyPaintCanvas(width=width, height=height)
                        if name == "list_layers":
                            payload = json.dumps(canvas.list_layers())
                        elif name == "create_layer":
                            res = canvas.create_layer(
                                name=args["name"],
                                below_layer=args.get("below_layer"),
                                above_layer=args.get("above_layer"),
                                mix_mode=args.get("mix_mode", "normal"),
                                opacity=float(args.get("opacity", 1.0)),
                                has_clipping=bool(args.get("has_clipping", False)),
                            )
                            payload = json.dumps({"layers": res})
                        elif name == "set_layer_props":
                            res = canvas.set_layer_props(
                                layer=args["layer"],
                                visible=args.get("visible"),
                                opacity=args.get("opacity"),
                                mix_mode=args.get("mix_mode"),
                                has_clipping=args.get("has_clipping"),
                                note=args.get("note", ""),
                            )
                            payload = json.dumps(res)
                        elif name == "clear_layer":
                            canvas.clear_layer(args["layer"], note=args.get("note", ""))
                            payload = json.dumps({"ok": True})
                        elif name == "draw_guides":
                            cnt = canvas.draw_guides(args.get("guides", []), note=args.get("note", ""))
                            payload = json.dumps({"guides_drawn": cnt})
                        elif name == "draw_wash_gradient":
                            canvas.draw_wash_gradient(
                                layer=args["layer"],
                                stage=args["stage"],
                                x0=float(args["x0"]),
                                y0=float(args["y0"]),
                                x1=float(args["x1"]),
                                y1=float(args["y1"]),
                                color0=args["color0"],
                                color1=args["color1"],
                                alpha0=float(args.get("alpha0", 1.0)),
                                alpha1=float(args.get("alpha1", 1.0)),
                                radial=bool(args.get("radial", False)),
                                note=args.get("note", ""),
                            )
                            payload = json.dumps({"ok": True})
                        elif name == "draw_brush_strokes":
                            cnt = canvas.draw_brush_strokes(
                                layer=args["layer"],
                                stage=args["stage"],
                                brush_type=args["brush_type"],
                                strokes=args.get("strokes", []),
                                color=args.get("color"),
                                size_px=args.get("size_px"),
                                opacity=args.get("opacity"),
                                note=args.get("note", ""),
                            )
                            payload = json.dumps({"strokes_drawn": cnt, "layer": args["layer"]})
                        elif name == "inspect_canvas":
                            inc = bool(args.get("include_guides", True))
                            img = canvas.render(include_guides=inc)
                            payload = [
                                {"type": "text", "text": f"Full canvas preview (include_guides={inc}):"},
                                {"type": "image", "data": _encode_pil_b64(img, 768), "mime_type": "image/png"},
                            ]
                        elif name == "inspect_region":
                            inc = bool(args.get("include_guides", False))
                            img = canvas.render_region(
                                float(args["x0"]),
                                float(args["y0"]),
                                float(args["x1"]),
                                float(args["y1"]),
                                include_guides=inc,
                                out_dim=768,
                            )
                            payload = [
                                {"type": "text", "text": f"Zoomed region [{args['x0']}, {args['y0']}, {args['x1']}, {args['y1']}]:"},
                                {"type": "image", "data": _encode_pil_b64(img, 768), "mime_type": "image/png"},
                            ]
                        elif name == "undo_last":
                            undone = canvas.undo(int(args.get("count", 1)), note=args.get("note", ""))
                            payload = json.dumps({"undone": undone})
                        elif name == "finish_painting":
                            finished = True
                            summary = args.get("summary", "Painting finished.")
                            canvas.guides_visible = False
                            try:
                                canvas.set_layer_props("rough_sketch", visible=False)
                            except Exception:
                                pass
                            payload = json.dumps({"ok": True, "finished": True})
                        else:
                            payload = json.dumps({"error": f"Unknown tool: {name}"})

                    tool_results.append({"type": "function_result", "call_id": call_id, "name": name, "result": payload})
                except Exception as exc:
                    print(f"    [ERROR] {name}: {exc}")
                    tool_results.append(
                        {"type": "function_result", "call_id": call_id, "name": name, "is_error": True, "result": str(exc)}
                    )

                trace_log.append({"turn": turn, "tool": name, "note": note, "turn_usage": u})

            if finished:
                break

            interaction = client.interactions.create(
                model=model,
                previous_interaction_id=interaction.id,
                system_instruction=SYSTEM_INSTRUCTION,
                input=tool_results,
                tools=TOOLS,
            )

        assert canvas is not None
        final_img = canvas.render(include_guides=False)
        guides_img = canvas.render(include_guides=True)

        final_path = out_dir / "final.png"
        guides_path = out_dir / "with_guides.png"
        mp4_path = out_dir / "timelapse.mp4"
        trace_path = out_dir / "trace.json"

        final_img.save(final_path)
        guides_img.save(guides_path)
        trace_path.write_text(
            json.dumps({"total_usage": total_usage, "trace": trace_log}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if canvas.timeline:
            export_timelapse_mp4(
                timeline=canvas.timeline,
                final_rgb=np.array(final_img, dtype=np.uint8),
                output_path=mp4_path,
                fps=fps,
            )

        return {
            "model": model,
            "turns": turn,
            "finished": finished,
            "summary": summary,
            "total_usage": total_usage,
            "frames": len(canvas.timeline),
            "final_png": str(final_path),
            "with_guides_png": str(guides_path),
            "timelapse_mp4": str(mp4_path) if canvas.timeline else None,
            "trace_json": str(trace_path),
        }
    finally:
        if canvas is not None:
            canvas.close()
