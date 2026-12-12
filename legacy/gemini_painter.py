from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from google import genai
from PIL import Image

from engine.canvas_board import MultiLayerCanvas, PAINT_LAYERS, STYLE_PRESETS, VALID_LAYERS
from engine.timelapse import export_timelapse_mp4

SYSTEM_INSTRUCTION = """You are a master human-like digital painter using a multi-layer drawing board.
You MUST paint step by step like a real artist, NOT by dumping random shapes.

Canvas coordinates: normalized [0.0, 1.0] x [0.0, 1.0], where (0, 0) is top-left and (1, 1) is bottom-right.

Recommended artistic workflow:
1. `setup_canvas`: Choose an appropriate style (`watercolor`, `oil`, `ink`, `cel`, `sketch`) and base paper/sky color.
2. `draw_guide_lines`: Draw TRUE construction lines on the `construction` layer (horizon line, perspective rays, proportion boxes/ellipses for key subjects). These guides will be visible during drafting and automatically hidden in the final artwork.
3. Paint in depth order using `draw_strokes` on separate layers:
   - `background`: Sky, moon/sun, distant atmosphere, soft gradients (`polygon` with `gradient_to`, `wash_gradient`).
   - `midground`: Sea, distant hills/city, water reflections (`polygon`, `brush_dab`, `wash_gradient`).
   - `foreground`: Main subjects (cliffs, lighthouse, boats, trees, characters) with rich shapes and silhouettes.
   - `lineart`: Clean, expressive structural lines (`bezier`, smooth `polyline`) where appropriate for the style.
   - `shading`: Moonlight beams, highlights, rim light, shadows, foam/sparkle accents (`wash_gradient`, `brush_dab`, `bezier`).
4. **Visual Feedback Loop**: After finishing major stages (e.g. after background+midground, after foreground, and before finishing), ALWAYS call `inspect_canvas` to look at your actual rendered canvas! Critique proportions, contrast, silhouette clarity, and alignment with your construction guides. Use `undo_last`, `clear_layer`, or additional `draw_strokes` to fix any issues.
5. `finish_painting`: Call this when the artwork looks cohesive, balanced, and complete.

IMPORTANT:
- Write every `note` parameter in concise, natural Chinese (15-35 chars) describing your artistic thought/intent for that step — it will be shown as captions in the time-lapse video!
- Batch related strokes (e.g. 5 to 25 strokes) per `draw_strokes` call so each turn makes meaningful visual progress.
- Ensure high contrast, clear focal point, and harmonious colors. Do not leave large unintended blank gaps."""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "setup_canvas",
        "description": "Initialize canvas painting style and base background/paper color.",
        "parameters": {
            "type": "object",
            "properties": {
                "style": {
                    "type": "string",
                    "enum": list(STYLE_PRESETS.keys()),
                    "description": "Painting style preset.",
                },
                "background_color": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Base RGB [r, g, b] 0-255.",
                },
                "note": {"type": "string", "description": "Short Chinese note explaining your style choice."},
            },
            "required": ["style", "note"],
        },
    },
    {
        "type": "function",
        "name": "draw_guide_lines",
        "description": "Draw true construction/perspective guide lines on the construction layer (hidden in final export).",
        "parameters": {
            "type": "object",
            "properties": {
                "guides": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["horizon", "line", "rect", "ellipse"]},
                            "y": {"type": "number", "description": "For horizon/rect/ellipse (0..1)."},
                            "x": {"type": "number", "description": "For rect/ellipse center x (0..1)."},
                            "w": {"type": "number", "description": "For rect/ellipse width (0..1)."},
                            "h": {"type": "number", "description": "For rect/ellipse height (0..1)."},
                            "x0": {"type": "number"},
                            "y0": {"type": "number"},
                            "x1": {"type": "number"},
                            "y1": {"type": "number"},
                            "color": {"type": "array", "items": {"type": "integer"}},
                        },
                        "required": ["type"],
                    },
                },
                "note": {"type": "string", "description": "Short Chinese note explaining the composition structure."},
            },
            "required": ["guides", "note"],
        },
    },
    {
        "type": "function",
        "name": "draw_strokes",
        "description": "Draw a batch of strokes/shapes onto a specific paint layer.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string", "enum": list(PAINT_LAYERS)},
                "stage": {
                    "type": "string",
                    "enum": ["sketch", "base_color", "midground", "foreground", "lineart", "shading", "refine"],
                },
                "strokes": {
                    "type": "array",
                    "description": "List of stroke objects. Supported types: 'bezier', 'polyline', 'polygon', 'brush_dab', 'wash_gradient'.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": ["bezier", "polyline", "polygon", "brush_dab", "wash_gradient"],
                            },
                            "color": {"type": "array", "items": {"type": "integer"}, "description": "RGB [r,g,b] 0-255."},
                            "alpha": {"type": "number", "description": "0.0 to 1.0."},
                            "softness": {"type": "number", "description": "Edge softness 0.0 to 1.0."},
                            "width": {"type": "number", "description": "Normalized stroke width e.g. 0.004."},
                            "taper": {"type": "boolean"},
                            "x0": {"type": "number"},
                            "y0": {"type": "number"},
                            "cx": {"type": "number"},
                            "cy": {"type": "number"},
                            "cx1": {"type": "number"},
                            "cy1": {"type": "number"},
                            "cx2": {"type": "number"},
                            "cy2": {"type": "number"},
                            "x1": {"type": "number"},
                            "y1": {"type": "number"},
                            "points": {
                                "type": "array",
                                "items": {"type": "array", "items": {"type": "number"}},
                                "description": "Array of [x, y] normalized points for polyline or polygon.",
                            },
                            "smooth": {"type": "boolean"},
                            "closed": {"type": "boolean"},
                            "gradient_to": {"type": "array", "items": {"type": "integer"}},
                            "gradient_dir": {"type": "string", "enum": ["vertical", "horizontal", "radial"]},
                            "outline_color": {"type": "array", "items": {"type": "integer"}},
                            "outline_width": {"type": "number"},
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "w": {"type": "number"},
                            "h": {"type": "number"},
                            "rx": {"type": "number"},
                            "ry": {"type": "number"},
                            "angle_deg": {"type": "number"},
                            "brush_name": {"type": "string", "enum": ["flat", "vertical", "fine", "oil", "oil_small"]},
                        },
                        "required": ["type", "color"],
                    },
                },
                "note": {"type": "string", "description": "Short Chinese note explaining this painting step."},
            },
            "required": ["layer", "stage", "strokes", "note"],
        },
    },
    {
        "type": "function",
        "name": "inspect_canvas",
        "description": "Render and view the current canvas image to critique composition, proportions, and colors.",
        "parameters": {
            "type": "object",
            "properties": {
                "include_guides": {
                    "type": "boolean",
                    "description": "Whether to show construction guides in the preview.",
                },
                "note": {"type": "string", "description": "What you want to inspect."},
            },
        },
    },
    {
        "type": "function",
        "name": "clear_layer",
        "description": "Clear a specific layer to redraw it.",
        "parameters": {
            "type": "object",
            "properties": {
                "layer": {"type": "string", "enum": list(VALID_LAYERS)},
                "note": {"type": "string"},
            },
            "required": ["layer", "note"],
        },
    },
    {
        "type": "function",
        "name": "undo_last",
        "description": "Undo the last N drawing operations.",
        "parameters": {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "note": {"type": "string"},
            },
        },
    },
    {
        "type": "function",
        "name": "finish_painting",
        "description": "Hide construction guides and finalize the artwork.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Final Chinese summary of the finished artwork."},
            },
            "required": ["summary"],
        },
    },
]


def _encode_pil_png_b64(img: Image.Image, max_dim: int = 768) -> str:
    if max(img.size) > max_dim:
        img = img.copy()
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_gemini_painting(
    prompt: str,
    output_dir: str | Path,
    model: str = "gemini-4-hydrogen",
    ref_image_path: str | Path | None = None,
    width: int = 1024,
    height: int = 1024,
    max_turns: int = 24,
    fps: int = 8,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    canvas = MultiLayerCanvas(width=width, height=height, style="watercolor")
    client = genai.Client()

    initial_input: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"请使用画板工具创作这幅画：{prompt}\n"
                "请严格遵循：设定画风与底色 → 画辅助线拆解构图与前中后景 → 按远景/中景/前景/线稿/光影分层作画 → "
                "期间多次调用 inspect_canvas 审图并纠偏 → 最后调用 finish_painting 完成作品。"
            ),
        }
    ]
    if ref_image_path is not None:
        ref_img = Image.open(ref_image_path).convert("RGB")
        initial_input.append({"type": "text", "text": "参考图如下（请提炼其构图、色彩与结构，用你的画笔重新绘制）："})
        initial_input.append({"type": "image", "data": _encode_pil_png_b64(ref_img), "mime_type": "image/png"})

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

    while turn < max_turns and not finished:
        turn += 1
        steps = getattr(interaction, "steps", None) or []
        function_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]

        if not function_calls:
            # Model finished without calling finish_painting or replied with text
            text_parts = []
            for s in steps:
                if getattr(s, "type", None) == "model_output":
                    for c in getattr(s, "content", []) or []:
                        if getattr(c, "type", None) == "text":
                            text_parts.append(c.text)
            if text_parts:
                print(f"[Turn {turn}] Model text: {' '.join(text_parts)[:200]}")
            break

        tool_results: list[dict[str, Any]] = []
        for fc in function_calls:
            name = fc.name
            call_id = fc.id
            args = dict(fc.arguments or {})
            print(f"[Turn {turn}] -> {name}({args.get('note') or args.get('style') or args.get('layer') or ''})")

            if name == "setup_canvas":
                res = canvas.setup(
                    style=args.get("style"),
                    background_color=args.get("background_color"),
                    note=args.get("note", ""),
                )
                tool_results.append(
                    {"type": "function_result", "call_id": call_id, "name": name, "result": json.dumps(res)}
                )
            elif name == "draw_guide_lines":
                cnt = canvas.draw_guides(args.get("guides", []), note=args.get("note", ""))
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": json.dumps({"ok": True, "guides_drawn": cnt}),
                    }
                )
            elif name == "draw_strokes":
                cnt = canvas.draw_strokes(
                    layer=args["layer"],
                    stage=args["stage"],
                    strokes=args.get("strokes", []),
                    note=args.get("note", ""),
                )
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": json.dumps({"ok": True, "strokes_drawn": cnt, "layer": args["layer"]}),
                    }
                )
            elif name == "inspect_canvas":
                inc = bool(args.get("include_guides", True))
                snap = canvas.render(include_guides=inc)
                b64 = _encode_pil_png_b64(snap, max_dim=768)
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": [
                            {"type": "text", "text": f"Current canvas preview (include_guides={inc}):"},
                            {"type": "image", "data": b64, "mime_type": "image/png"},
                        ],
                    }
                )
            elif name == "clear_layer":
                ok = canvas.clear_layer(args["layer"], note=args.get("note", ""))
                tool_results.append(
                    {"type": "function_result", "call_id": call_id, "name": name, "result": json.dumps({"ok": ok})}
                )
            elif name == "undo_last":
                undone = canvas.undo(int(args.get("count", 1)), note=args.get("note", ""))
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": json.dumps({"ok": True, "undone": undone}),
                    }
                )
            elif name == "finish_painting":
                finished = True
                summary = args.get("summary", "Painting finished.")
                canvas.set_guides_visible(False)
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": json.dumps({"ok": True, "finished": True}),
                    }
                )
            else:
                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "is_error": True,
                        "result": f"Unknown tool: {name}",
                    }
                )

            trace_log.append({"turn": turn, "tool": name, "note": args.get("note", args.get("summary", ""))})

        if finished:
            break

        interaction = client.interactions.create(
            model=model,
            previous_interaction_id=interaction.id,
            system_instruction=SYSTEM_INSTRUCTION,
            input=tool_results,
            tools=TOOLS,
        )

    final_img = canvas.render(include_guides=False)
    guides_img = canvas.render(include_guides=True)

    final_path = out_dir / "final.png"
    guides_path = out_dir / "with_guides.png"
    mp4_path = out_dir / "timelapse.mp4"
    trace_path = out_dir / "trace.json"

    final_img.save(final_path)
    guides_img.save(guides_path)
    trace_path.write_text(json.dumps(trace_log, ensure_ascii=False, indent=2), encoding="utf-8")

    import numpy as np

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
        "frames": len(canvas.timeline),
        "final_png": str(final_path),
        "with_guides_png": str(guides_path),
        "timelapse_mp4": str(mp4_path) if canvas.timeline else None,
        "trace_json": str(trace_path),
    }
