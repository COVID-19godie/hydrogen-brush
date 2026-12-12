from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from PIL import Image

from legacy.klecks_bridge import KlecksBridge
from engine.timelapse import export_timelapse_mp4

SYSTEM_INSTRUCTION = """You are a master human-like digital illustrator painting on Klecks (a professional multi-layer raster studio).
Canvas coordinates are normalized [0.0, 1.0] x [0.0, 1.0], where (0, 0) is top-left and (1, 1) is bottom-right.

MANDATORY HUMAN ARTIST WORKFLOW (Lineart-First + Dynamic Multi-Layer Coloring):
1. `init_canvas`: Set canvas dimensions and base paper/sky tone.
2. `draw_guides`: Draw TRUE construction lines on the `construction` layer (horizon line, perspective rays, proportion boxes/ellipses). These are hidden in the final artwork.
3. **Rough Sketch (`rough_sketch`)**: Create layer `rough_sketch` and use `sketchy` brush (light, loose strokes) to block out volumes, rock planes, boat silhouette, and lighthouse proportions.
4. **Clean Lineart (`clean_lineart`)**: Create layer `clean_lineart` ABOVE `rough_sketch` and use `pen` brush (varied `size_norm` & pressure in `points: [[x, y, pressure], ...]`) to draw crisp, expressive linework for main subjects (lighthouse, cottage, sailboat rigging, cliff edges, rocks). Once `clean_lineart` is solid, hide `rough_sketch` (`set_layer_props(layer="rough_sketch", visible=false)`).
5. **Dynamic Coloring & Shading UNDER `clean_lineart`**:
   - Create named layers using `below_layer="clean_lineart"` (e.g. `sky`, `clouds`, `midground_sea`, `cliff_base`, `lighthouse_base`, `boat_base`).
   - Use `draw_gradient` for seamless skies/water, `draw_polygon` or `flood_fill` for crisp base fills, `blend` brush for rich painterly color transitions, `sketchy` brush for organic textures (rock crevices, grass, waves, foliage), and `smudge` brush to soften edges!
   - Create clipping/blend-mode shading layers (e.g. `cliff_shadow` with `mix_mode="multiply"`, `has_clipping=true`, `opacity=0.65`) so shadows stay cleanly inside the base shapes!
6. **Atmosphere & Lighting ABOVE `clean_lineart`**:
   - Create layers with `above_layer="clean_lineart"` and `mix_mode="screen"` or `"overlay"` for moonlight glow, lighthouse beams, warm window light, and rim highlights.
7. **Visual Critique & Zoomed Detail (`inspect_canvas` & `inspect_region`)**:
   - Call `inspect_canvas` after lineart, after base coloring, and before finishing.
   - ALWAYS call `inspect_region` on key focal areas (e.g. lighthouse + cottage, sailboat) to zoom in and paint fine details (brick/window mullions, rigging, foam, rock texture) so the artwork never looks like a simple stick-figure!
8. `finish_painting`: Call when cohesive, richly textured, and complete.

IMPORTANT:
- Write every `note` in concise Chinese (15-35 chars) describing your artistic thinking — these appear as captions in the time-lapse video!
- You MAY and SHOULD emit multiple tool calls in a single turn (e.g. `create_layer` + `draw_polygon` + `draw_brush_strokes` together) to save turns and finish all subjects (sky, sea, cliff, lighthouse, cottage, sailboat, lighting, and `inspect_region` detail pass) cleanly!
- Batch 8-30 strokes per `draw_brush_strokes` call for rich, fluid progress."""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "init_canvas",
        "description": "Initialize/reset the Klecks canvas with size and base background color.",
        "parameters": {
            "type": "object",
            "properties": {
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "bg_color": {"type": "array", "items": {"type": "integer"}, "description": "RGB [r,g,b]"},
                "note": {"type": "string"},
            },
            "required": ["note"],
        },
    },
    {
        "type": "function",
        "name": "list_layers",
        "description": "List all current layers with their index, mixMode, opacity, visibility, and clipping.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "create_layer",
        "description": "Create a new named layer (or update if exists) and activate it.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "below_layer": {"type": "string", "description": "Insert directly below this layer name (e.g. 'clean_lineart')."},
                "above_layer": {"type": "string", "description": "Insert directly above this layer name."},
                "mix_mode": {
                    "type": "string",
                    "enum": ["source-over", "multiply", "screen", "overlay", "darken", "lighten", "soft-light", "color-dodge"],
                },
                "opacity": {"type": "number", "description": "0.0 to 1.0"},
                "has_clipping": {"type": "boolean", "description": "Clip this layer to the layer below it."},
                "note": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "type": "function",
        "name": "set_layer_props",
        "description": "Modify visibility, opacity, mix_mode, or clipping of an existing layer.",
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
        "description": "Erase all pixels on a layer to redraw it.",
        "parameters": {
            "type": "object",
            "properties": {"layer": {"type": "string"}, "note": {"type": "string"}},
            "required": ["layer", "note"],
        },
    },
    {
        "type": "function",
        "name": "draw_guides",
        "description": "Draw true construction lines on the top 'construction' layer (hidden in final export).",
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
        "name": "draw_brush_strokes",
        "description": "Paint strokes on a layer using Klecks brushes ('pen', 'blend', 'sketchy', 'smudge', 'eraser').",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "stage": {
                    "type": "string",
                    "enum": ["sketch", "lineart", "base_color", "midground", "foreground", "shading", "refine"],
                },
                "brush_type": {"type": "string", "enum": ["pen", "blend", "sketchy", "smudge", "eraser"]},
                "color": {"type": "array", "items": {"type": "integer"}, "description": "Default RGB [r,g,b]"},
                "size_norm": {"type": "number", "description": "Brush size normalized to min(W,H), e.g. 0.004 for fine pen, 0.04 for broad blend."},
                "opacity": {"type": "number", "description": "0.0 to 1.0"},
                "strokes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "color": {"type": "array", "items": {"type": "integer"}},
                            "sizeNorm": {"type": "number"},
                            "opacity": {"type": "number"},
                            "points": {
                                "type": "array",
                                "items": {"type": "array", "items": {"type": "number"}},
                                "description": "[[x, y], ...] or [[x, y, pressure], ...] normalized 0..1",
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
        "name": "draw_polygon",
        "description": "Draw a crisp filled polygon (and optional outline) on a layer.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "stage": {"type": "string"},
                "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "fill_color": {"type": "array", "items": {"type": "integer"}},
                "opacity": {"type": "number"},
                "outline_color": {"type": "array", "items": {"type": "integer"}},
                "outline_width_norm": {"type": "number"},
                "note": {"type": "string"},
            },
            "required": ["layer", "stage", "points", "note"],
        },
    },
    {
        "type": "function",
        "name": "draw_gradient",
        "description": "Draw a smooth linear or radial gradient on a layer.",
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
                "grad_type": {"type": "string", "enum": ["linear", "linear-mirror", "radial"]},
                "opacity": {"type": "number"},
                "note": {"type": "string"},
            },
            "required": ["layer", "stage", "x0", "y0", "x1", "y1", "color0", "color1", "note"],
        },
    },
    {
        "type": "function",
        "name": "flood_fill",
        "description": "Paint-bucket flood fill at normalized (x, y) on the specified layer.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string"},
                "stage": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "color": {"type": "array", "items": {"type": "integer"}},
                "tolerance": {"type": "integer"},
                "grow": {"type": "integer"},
                "note": {"type": "string"},
            },
            "required": ["layer", "stage", "x", "y", "color", "note"],
        },
    },
    {
        "type": "function",
        "name": "inspect_canvas",
        "description": "View the full current canvas image to critique composition, lineart, and colors.",
        "parameters": {
            "type": "object",
            "properties": {"include_guides": {"type": "boolean"}, "note": {"type": "string"}},
        },
    },
    {
        "type": "function",
        "name": "inspect_region",
        "description": "Zoom into a normalized bounding box [x0, y0, x1, y1] to inspect and refine fine details.",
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
        "description": "Undo the last N Klecks history actions.",
        "parameters": {
            "type": "object",
            "properties": {"count": {"type": "integer"}, "note": {"type": "string"}},
        },
    },
    {
        "type": "function",
        "name": "finish_painting",
        "description": "Hide construction/rough_sketch guides and finalize the artwork.",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]

# Approximate AI Studio USD per 1M tokens (used for transparent local cost estimation)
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


def run_klecks_painting(
    prompt: str,
    output_dir: str | Path,
    model: str = "gemini-4-hydrogen",
    ref_image_path: str | Path | None = None,
    width: int = 1024,
    height: int = 1024,
    max_turns: int = 45,
    fps: int = 6,
    headless: bool = True,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client()

    with KlecksBridge(headless=headless) as bridge:
        initial_input: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"请使用 Klecks 专业画板创作这幅画：{prompt}\n"
                    "严格遵循人类画师流程：init_canvas → draw_guides 构图辅助线 → "
                    "rough_sketch 草稿 → clean_lineart 精稿线稿（隐藏草稿）→ "
                    "在线稿下方动态建多层铺色/光影（善用 multiply/screen 与 blend/sketchy/smudge 笔刷）→ "
                    "inspect_region 局部放大精修细节 → finish_painting。"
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
                        res = bridge.init_canvas(
                            width=int(args.get("width", width)),
                            height=int(args.get("height", height)),
                            bg_color=args.get("bg_color"),
                        )
                        payload: Any = json.dumps(res)
                    elif name == "list_layers":
                        payload = json.dumps(bridge.list_layers())
                    elif name == "create_layer":
                        res = bridge.create_layer(
                            name=args["name"],
                            below_layer=args.get("below_layer"),
                            above_layer=args.get("above_layer"),
                            mix_mode=args.get("mix_mode", "source-over"),
                            opacity=float(args.get("opacity", 1.0)),
                            has_clipping=bool(args.get("has_clipping", False)),
                        )
                        payload = json.dumps(res)
                    elif name == "set_layer_props":
                        res = bridge.set_layer_props(
                            layer=args["layer"],
                            visible=args.get("visible"),
                            opacity=args.get("opacity"),
                            mix_mode=args.get("mix_mode"),
                            has_clipping=args.get("has_clipping"),
                            note=args.get("note", ""),
                        )
                        payload = json.dumps(res)
                    elif name == "clear_layer":
                        res = bridge.clear_layer(args["layer"], note=args.get("note", ""))
                        payload = json.dumps(res)
                    elif name == "draw_guides":
                        res = bridge.draw_guides(args.get("guides", []), note=args.get("note", ""))
                        payload = json.dumps(res)
                    elif name == "draw_brush_strokes":
                        res = bridge.draw_brush_strokes(
                            layer=args["layer"],
                            stage=args["stage"],
                            brush_type=args["brush_type"],
                            strokes=args.get("strokes", []),
                            color=args.get("color"),
                            size_norm=args.get("size_norm"),
                            opacity=args.get("opacity"),
                            note=args.get("note", ""),
                        )
                        payload = json.dumps(res)
                    elif name == "draw_polygon":
                        res = bridge.draw_polygon(
                            layer=args["layer"],
                            stage=args["stage"],
                            points=args.get("points", []),
                            fill_color=args.get("fill_color"),
                            opacity=float(args.get("opacity", 1.0)),
                            outline_color=args.get("outline_color"),
                            outline_width_norm=float(args.get("outline_width_norm", 0.003)),
                            note=args.get("note", ""),
                        )
                        payload = json.dumps(res)
                    elif name == "draw_gradient":
                        res = bridge.draw_gradient(
                            layer=args["layer"],
                            stage=args["stage"],
                            x0=float(args["x0"]),
                            y0=float(args["y0"]),
                            x1=float(args["x1"]),
                            y1=float(args["y1"]),
                            color0=args["color0"],
                            color1=args["color1"],
                            grad_type=args.get("grad_type", "linear"),
                            opacity=float(args.get("opacity", 1.0)),
                            note=args.get("note", ""),
                        )
                        payload = json.dumps(res)
                    elif name == "flood_fill":
                        res = bridge.flood_fill(
                            layer=args["layer"],
                            stage=args["stage"],
                            x=float(args["x"]),
                            y=float(args["y"]),
                            color=args["color"],
                            tolerance=int(args.get("tolerance", 18)),
                            grow=int(args.get("grow", 1)),
                            note=args.get("note", ""),
                        )
                        payload = json.dumps(res)
                    elif name == "inspect_canvas":
                        inc = bool(args.get("include_guides", True))
                        b64 = bridge.export_png_b64(include_guides=inc, max_dim=768)
                        payload = [
                            {"type": "text", "text": f"Full canvas preview (include_guides={inc}):"},
                            {"type": "image", "data": b64, "mime_type": "image/png"},
                        ]
                    elif name == "inspect_region":
                        inc = bool(args.get("include_guides", False))
                        b64 = bridge.export_region_png_b64(
                            float(args["x0"]),
                            float(args["y0"]),
                            float(args["x1"]),
                            float(args["y1"]),
                            include_guides=inc,
                            out_dim=768,
                        )
                        payload = [
                            {
                                "type": "text",
                                "text": f"Zoomed region [{args['x0']}, {args['y0']}, {args['x1']}, {args['y1']}]:",
                            },
                            {"type": "image", "data": b64, "mime_type": "image/png"},
                        ]
                    elif name == "undo_last":
                        res = bridge.undo(int(args.get("count", 1)), note=args.get("note", ""))
                        payload = json.dumps(res)
                    elif name == "finish_painting":
                        finished = True
                        summary = args.get("summary", "Painting finished.")
                        bridge.guides_visible = False
                        # Hide rough_sketch if still visible
                        try:
                            bridge.set_layer_props("rough_sketch", visible=False)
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

        final_img = bridge.export_pil(include_guides=False, max_dim=max(width, height))
        guides_img = bridge.export_pil(include_guides=True, max_dim=max(width, height))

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

        if bridge.timeline:
            export_timelapse_mp4(
                timeline=bridge.timeline,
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
            "frames": len(bridge.timeline),
            "final_png": str(final_path),
            "with_guides_png": str(guides_path),
            "timelapse_mp4": str(mp4_path) if bridge.timeline else None,
            "trace_json": str(trace_path),
        }
