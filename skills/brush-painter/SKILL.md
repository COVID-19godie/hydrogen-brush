---
name: brush-painter
description: Use the local MyPaint physical brush daemon via brush_cli.py to paint multi-layer artwork, inspect intermediate PNGs, and export final.png + timelapse.mp4 + project.ora.
---

# Physical Brush Painting (`brush_cli.py`)

Canvas daemon: `/Users/zmg/Documents/brush/brush_cli.py` (`127.0.0.1:18923`).
Coordinates are normalized `0.0..1.0` (`(0,0)` top-left). Colors are `[R, G, B]` (`0..255`).

## 1. Universal 3-Step Workflow

1. **Pick `--style` & Read ONLY Its `guide.md`** (paper, palette, and allowed brushes are auto-loaded from `config.json`; read ONLY the chosen style's guide to save context):
   - `boneless_watercolor` (没骨水彩) → [guide.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/boneless_watercolor/guide.md)
   - `chinese_ink` (国风墨韵) → [guide.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/chinese_ink/guide.md)
   - `colored_pencil` (彩铅叠色) → [guide.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/colored_pencil/guide.md)
   - `cel_shading` (赛璐珞平涂) → [guide.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/cel_shading/guide.md)

   ```bash
   /Users/zmg/Documents/brush/brush_cli.py init --id my_art --width 1024 --height 1024 --style boneless_watercolor
   /Users/zmg/Documents/brush/brush_cli.py reference -j '{"image_path":"/abs/path/ref.png","mode":"lineart","opacity":0.95}'
   /Users/zmg/Documents/brush/brush_cli.py lineart-check   # 线稿模式必跑：诊断断线与漏区风险
   /Users/zmg/Documents/brush/brush_cli.py analyze-ref
   ```
2. **Paint Broad → Medium → Fine (PS-Style Layers)**:
   - `init --style` auto-creates the style's `base_layers` (with `mix_mode`/`clip`). Add extra refinement layers anytime via `layer create --name <n> [--above <l>] [--mix-mode multiply|screen|pigment] [--clip true]`.
   - Pass `"role": "broad" | "medium" | "fine"` (or explicit `size_px`) and use only the `allowed_brushes` listed in your style's `guide.md` (disallowed brushes auto-fallback with a warning).
   - For high-density strokes in 1 call, use `batch_script` with `c.stroke(...)`, `c.selection(...)`, `c.ink_wash(...)`, `c.dabs(...)`.
   - **按图类型自选分区/抠图方法**（勿死用单一方法）：
     - 纯线稿 / 细发丝 / 衣褶：`analyze-ref --method trapped_ball`（默认 `auto` 对线稿即走此路）；漏掉的细发丝/睫毛用 `c.selection("roi_sam", bbox=[x0,y0,x1,y1], points=[[x,y]])` 局部放大点选。
     - 带底色插画 / 照片：`analyze-ref --method color_regions`，局部同色块用 `c.selection("color_seed", x=..., y=..., tol=18)`。
     - 人物/物体前景与飘逸发丝抠图：`c.selection("fg_matte", refine_hair=True)`（`invert=True` 可选背景）。
     - 常规语义补选：`c.selection("sam_point", x=..., y=..., neg_points=[[x,y],...])`。
3. **Mandatory QA Review Gate, Hide Construction & Finish**:
   - **必经审稿闭环**（每个阶段 checkpoint 及 `finish` 前必须执行，否则 `finish` 会触发 `skipped_inspect` / `skipped_qa_log` 警告）：
     1. 运行 `inspect --no-guides`（对照 `qa_metrics.qa_groups` 的 `tone` / `color` / `structure` / `containment` 四组指标）；有问题区域用 `region --region-id <id> --grid` 放大核查。
     2. 修复最明显缺陷，并运行 `qa-log` 记录 `verdict` / `issue` / `repair` / `score` 到 `qa_history.jsonl`。
   - Hide `construction` before `finish` (exports `final.png`, `timelapse.mp4`, `project.ora`, `layers/*.png`).

## 2. Core CLI Reference (JSON via `--json`, `--file`, or `stdin`)

```bash
# Gradient wash
/Users/zmg/Documents/brush/brush_cli.py wash -j '{"layer":"background","stage":"blockin","x0":0,"y0":0,"x1":0,"y1":0.7,"color0":[195,215,232],"color1":[244,234,216]}'

# Curved strokes (Catmull-Rom + pressure)
/Users/zmg/Documents/brush/brush_cli.py stroke -j '{"layer":"foreground","stage":"detail","role":"fine","brush_type":"pencil","color":[40,35,32],"size_px":2.4,"opacity":0.85,"strokes":[{"points":[[0.35,0.32,0.5],[0.42,0.25,0.9],[0.55,0.26,0.85]]}]}'

# Batch Python script (50-300 strokes in 1 call)
/Users/zmg/Documents/brush/brush_cli.py batch_script -j '{"code":"c.selection(\"set\", points=[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]], feather_px=1.2)\nc.stroke(\"midground\", \"smudge_paint\", [{\"points\":[[0.25,0.3,0.6],[0.75,0.7,0.7]]}], size_px=32, opacity=0.6)"}'

# Inspect, QA Log & Finish
/Users/zmg/Documents/brush/brush_cli.py inspect --no-guides
/Users/zmg/Documents/brush/brush_cli.py region --region-id 5 --grid
/Users/zmg/Documents/brush/brush_cli.py qa-log -j '{"verdict":"pass","issue":"","repair":"","score":88}'
/Users/zmg/Documents/brush/brush_cli.py layer props --name construction --visible false
/Users/zmg/Documents/brush/brush_cli.py finish --title my_art --close
```
