---
name: brush-painter
description: Use the local MyPaint physical brush daemon via brush_cli.py to paint multi-layer artwork with organic spline strokes, hatching, strands, and dab clusters, inspect intermediate PNGs, and export final.png + timelapse.mp4.
---

# Physical Brush Painting Workflow (`brush_cli.py`)

You are painting on a real multi-layer **libmypaint** physical canvas controlled via `/Users/zmg/Documents/brush/brush_cli.py`.
The CLI automatically starts and talks to a fast local FastAPI daemon (`127.0.0.1:18923`) so the canvas stays in memory across steps.

All coordinates are normalized `0.0` to `1.0` (`(0,0)` top-left, `(1,1)` bottom-right). Colors are `[R, G, B]` (`0..255`).

## 1. Standard Painting Pipeline (3 Hard Gates + Never Skip Steps)

> **Banned Plastic Shortcuts**: `fill_shape`, `light_volume`, and `impasto` are **disabled** in the engine. Never try to fake oil painting with flat polygons or Sobel emboss. Every visual mass must be built with real `libmypaint` physical strokes (`blend_paint`, `impressionism`, `dry_brush`, `imp_details`, `smudge_paint`, `pencil`, `charcoal`).

### Workflow A — Structural Line-Art-Guided Painting (No Stiff Outlines)
Use an image-gen model **only to generate a clean reference** for spatial layout & proportion, then paint **structurally** with `libmypaint` so the final artwork stands on **form, light/shadow, and edges — NOT dark outlines**:

1. **Pick a Style Preset (`--style`) & Extract Spatial Structure (`analyze-ref`)**:
   Choose one of the 4 curated style presets on `init` (returns `style_guide` with paper, recommended/avoided brushes, and palette):
   - **`boneless_watercolor`** (没骨水彩 — still life, botanicals, soft light): cold-pressed paper `[250,247,240]`, feathered `selection` + `wash` / `smudge_paint` volumes, tapered leaf strokes, `watercolor_bleed`, **no stiff outlines** (`construction` hidden).
   - **`chinese_ink`** (国风墨韵 · 《归鞘》笔法 — landscapes, plum/bamboo/persimmon, literati subjects): warm Xuan paper `[244,238,224]`, 5 ink tones (焦/浓/重/淡/清墨) + 1–2 poetic accents (花青/赭石/朱砂); **use an asymmetric literati ink-painting line-art reference** (with generous negative space 留白). `calligraphy` / fine `dry_brush` (`<=3.5px`) with **nail-head entry -> rhythmic mid-press -> rat-tail lift (`0.85 -> 0.55 -> 0.15`)**; for **broad ink leaves**, fill the full leaf body with **3 overlapping `smudge_paint` (`16–24px`) sweeps** broken with `dan_mo`, let `watercolor_bleed` bloom the ink edges, and finish on `foreground` with **staggered, non-identical lateral veins** (alternate left/right attachment points, varied count/length/opacity per leaf — never symmetric rubber-stamped veins!). Anchor fruit calyxes and stems directly onto the fruit `bbox` top edge so stems/calyxes never float detached.
   - **`colored_pencil`** (彩铅叠色 — botanicals, pastries, cute animals, warm still life): toothy warm ivory paper `[250,247,241]` (`paper_style="watercolor"`, `grain=0.45`). Build **light-to-dark translucent layers** with fine `pencil` (`2.0–4.5px`) and curved directional `hatch` strokes following 3D form, letting paper tooth show through light tones; **never use pure black `[0,0,0]` for shadows** — layer cool violet/sepia/deep olive over warm base tones; gently burnish focal midtones with `smudge_paint`; lift crisp specular highlights & whiskers with `eraser`. **NEVER call `watercolor_bleed`** or splatter brushes (`watercolor`/`fan_brush`/`splash`/`dry_brush >=8px`).
   - **`cel_shading`** (赛璐珞平涂 — anime characters, vibrant illustrations): smooth bright paper `[252,252,255]` (`paper_style="none"`, `grain=0.0`). **Do NOT re-draw the lineart**: call `reference -j '{"image_path":"/abs/path/genga.png","mode":"lineart"}'` so the white background turns transparent and the original crisp anti-aliased ink lines sit on a visible top `lineart` layer (default warm indigo-brown `[36,28,44]`, overridable via `line_color`), with all subsequent layers created automatically underneath it. Read `ref_structure.png` and `ref_structure_zoom.png` (zoomed focal map with up to 64 pixel-exact closed regions `R0..R63`), then use **`c.selection('region', ids=[...], feather_px=0.4)`** + `wash`/`calligraphy` for **0-spill, 0-halo pixel-exact flat fills** and **crisp 2-step hue-shifted cel shadows** (二分色块 — never muddy gray/black!), plus `calligraphy`/`eraser` hair-shine bands & eye catchlights. **NEVER use `charcoal`, `hatch`, or `watercolor_bleed`**.
   ```bash
   /Users/zmg/Documents/brush/brush_cli.py init --id my_art --width 1024 --height 1024 --style boneless_watercolor
   /Users/zmg/Documents/brush/brush_cli.py reference -j '{"image_path":"/abs/path/line_art_ref.png","mode":"sketch","opacity":0.16}'
   /Users/zmg/Documents/brush/brush_cli.py analyze-ref
   ```
   Read `ref_structure.png` (`contours` + `regions`) to lock down exact `0..1` coordinates.
2. **Structural Underdrawing (`construction` layer — Structure, Not Just Outlines!)**:
   - Never draw a flat coloring-book outline and leave it on top.
   - On `construction` (which will be **hidden before `finish`**), sketch **3D structure**:
     - Symmetry axes & perspective ellipses (e.g. vase neck/belly/foot cross-sections),
     - Sphere/cylinder cross-contours and **core shadow terminators (明暗交界线)** + cast shadow footprints,
     - Branch rhythms & leaf center-spines (叶脉中轴).
3. **Form-Following Directional Painting (Paint Volumes, Not Blind Dots)**:
   - **Large Volumes (`far_bg` / `midground`)**: Use `c.selection('set', points=reg['polygon'], feather_px=1.2)` (keep feathering tight `1.0–1.5px` so edges stay crisp) when you want a clean silhouette, then paint **curved, form-following `stroke`s** that wrap around the 3D surface instead of random flat `dabs`!
   - **Small Shapes (Leaves, Petals, Stems)**: **NEVER drop big round `dabs` blobs onto small leaves!** In watercolor, paint each leaf with tapered directional `stroke`s along its midrib; in `chinese_ink`, sweep broad `calligraphy` (`16–24px`) side-brush blotches + crisp `1.8px` veins.
   - **Lost & Found Edges**: Clear `selection` (`c.selection('clear')`), add crisp focal darks/highlights, and keep `watercolor_bleed` subtle (`bleed_px=1.5`) so shapes never turn blurry.
4. **Hide Construction Outlines, Export Editable `.ora` & Finish**:
   - Set `construction` to `visible: false`.
   - `finish` exports `final.png`, `timelapse.mp4`, **plus `project.ora` (OpenRaster) and `layers/*.png`** so a human artist can open all layers in Krita / MyPaint / GIMP and continue painting — and you can resume their edited `.ora` anytime via `init --from-ora <path>`.

### Workflow B — Reference-Guided Oil Painting (Optional Heavy Underlay)
1. **Initialize & Load Reference**:
   ```bash
   /Users/zmg/Documents/brush/brush_cli.py init --id my_painting --width 1024 --height 1024 --bg 244,240,232
   /Users/zmg/Documents/brush/brush_cli.py reference -j '{"image_path":"/abs/path/ref.jpg","mode":"sketch","opacity":0.22}'
   /Users/zmg/Documents/brush/brush_cli.py analyze-ref
   /Users/zmg/Documents/brush/brush_cli.py segment-ref
   ```
   Read `ref_structure.png` (numbered contours + 8-color `OIL_PIGMENTS` limited palette) and `ref_segments.png` (FastSAM foreground/midground mask IDs).
2. **Gate 1 — Form Accuracy (`rough_sketch`, 形准)**:
   - Sketch primary contours on `rough_sketch` (`charcoal` / `pencil`, `sketch: true`) guided by `c.ref_contours()` (or `guides`).
   - Run `inspect --compare-ref --overlay-ref 0.35 --grid` and have a **fresh `flash` Critic subagent** verify proportions & placement before any color is laid down.
3. **Gate 2 — Layered Aerial Perspective & Color/Value (`paint_underlay`, 色准 + 光影准 + 空间遮挡)**:
   - Pass the FastSAM `fg_ids` and `mid_ids` from `ref_segments.png` to `paint_underlay` (or use `pt_paint` for fine-grained single-layer / `bbox` / `mask_id` painting):
     ```bash
     /Users/zmg/Documents/brush/brush_cli.py paint_underlay -j '{"fg_ids":[...],"mid_ids":[...],"max_layers":4,"max_size":512,"bg_brush":"blend_paint","mid_brush":"dry_brush","fg_brush":"dry_brush"}'
     # Or target a single layer / FastSAM mask / bbox with custom brush & stroke cap:
     /Users/zmg/Documents/brush/brush_cli.py pt_paint -j '{"layer":"foreground","mask_id":2,"brush_type":"dry_brush","max_layers":5,"max_strokes":600}'
     ```
   - This runs Paint Transformer on CPU and renders **back-to-front** through `libmypaint` (`far_bg` with soft `blend_paint`, `midground` with `impressionism`, `foreground` with crisp `dry_brush`) so occlusion & depth separation are physically built in.
   - Run `inspect --compare-ref --grayscale --grid` and have the **Critic subagent** verify the 5-value light/shadow structure.
4. **Gate 3 — Focal Refinement & Lost/Found Edges (`detail`)**:
   - Inspect focal subjects with `region --grid` (`x0,y0,x1,y1`).
   - Use `smudge_paint` to soften lost background/shadow edges, `dry_brush` / `imp_details` for crisp painterly focal highlights & cast shadows, and `pencil` / `strands` for fine accents.
   - Run `inspect --compare-ref` + `region --grid` for final Critic sign-off, then hide `construction`/`rough_sketch` and run `finish`.

## 2. Big-to-Small Brush Roles (`role` + `brush_type`)

**Always paint from Broad -> Medium -> Fine.** Pass `"role": "broad" | "medium" | "fine"` in `stroke` / `hatch` / `strands` / `dabs` so the engine automatically clamps `size_px` to safe physical ranges and prevents splatter/blob brushes from ruining fine details.
(See `/Users/zmg/Documents/brush/assets/brush_swatches.png` for the calibrated visual swatch sheet of all 19 presets at `2.5 / 10 / 30 px`.)

- **`role: "broad"` (26–95 px, default 48 px)** — Block-in silhouettes, sky/wall textures, large shadow/light planes:
  - Best: `smudge_paint` (rich & smooth!), `blend_paint` (very sheer glaze ~25% opacity), `calligraphy` (clean flat ribbon), `impressionism` (painterly dabs). **Avoid `dry_brush` at broad/medium sizes** (it speckles heavily at >=10px).
- **`role: "medium"` (8–26 px, default 14 px)** — Form transitions, drapery folds, hair bundles, foliage clusters, hatching:
  - Best: `smudge_paint`, `blend_paint`, `calligraphy`, `impressionism`, `imp_details`, `charcoal`, `long_grass`, `short_grass`
- **`role: "fine"` (1.2–4.5 px, default 2.4 px)** — Eyes, lashes, pupils, catchlights, nostrils, lip parting, fine hair wisps:
  - Best: `pencil` (cleanest & crispest!), `charcoal`, `imp_details`, `short_grass`
  - **Avoid on fine details**: `watercolor`, `fan_brush`, `splash` (heavy splatter) and `pointy_ink` (large halo); if passed with `role: "fine"`, the engine automatically falls back to `pencil`.
- **Pure blenders (no pigment)**: `blending_knife`, `wet_knife` only push existing paint on the same layer.
- **Erase**: `eraser`

## 3. Command Reference (JSON via `--json`, `--file`, or `stdin`)

Using heredoc `<<'EOF'` avoids shell quoting issues:

```bash
# Construction guides
/Users/zmg/Documents/brush/brush_cli.py guides <<'EOF'
{
  "note": "构图辅助线",
  "guides": [
    {"type": "horizon", "y": 0.62},
    {"type": "ellipse", "x": 0.5, "y": 0.42, "w": 0.28, "h": 0.36}
  ]
}
EOF

# Gradient wash
/Users/zmg/Documents/brush/brush_cli.py wash <<'EOF'
{
  "layer": "background", "stage": "blockin",
  "x0": 0.0, "y0": 0.0, "x1": 0.0, "y1": 0.7,
  "color0": [195, 215, 232], "color1": [244, 234, 216],
  "note": "天空暖冷渐变"
}
EOF

# Organic curved strokes (Catmull-Rom + pressure taper + tilt + role)
/Users/zmg/Documents/brush/brush_cli.py stroke <<'EOF'
{
  "layer": "foreground", "stage": "detail", "role": "fine", "brush_type": "pencil",
  "color": [40, 35, 32], "size_px": 2.4, "opacity": 0.85,
  "note": "主轮廓曲线",
  "strokes": [
    {"points": [[0.35, 0.32, 0.5], [0.42, 0.25, 0.9], [0.55, 0.26, 0.85], [0.62, 0.36, 0.4]]}
  ]
}
EOF

# Directional hatching shadow
/Users/zmg/Documents/brush/brush_cli.py hatch <<'EOF'
{
  "layer": "mid_shadow", "stage": "blockin", "brush_type": "charcoal",
  "x": 0.52, "y": 0.48, "w": 0.22, "h": 0.26,
  "angle_deg": -35, "spacing_px": 10, "cross": true, "curve": 0.14,
  "color": [55, 45, 50], "size_px": 5, "opacity": 0.45
}
EOF

# Flowing strands (hair / grass / folds)
/Users/zmg/Documents/brush/brush_cli.py strands <<'EOF'
{
  "layer": "foreground", "stage": "detail", "role": "fine", "brush_type": "pencil",
  "x0": 0.48, "y0": 0.22, "x1": 0.42, "y1": 0.56,
  "count": 22, "spread": 0.10, "curl": 0.09, "wave": 0.03,
  "color": [35, 28, 25], "color_end": [75, 55, 45], "size_px": 6, "opacity": 0.85
}
EOF

# Organic dab cluster (foliage / clouds / skin blending)
/Users/zmg/Documents/brush/brush_cli.py dabs <<'EOF'
{
  "layer": "midground", "stage": "blockin", "brush_type": "impressionism",
  "x": 0.3, "y": 0.45, "w": 0.32, "h": 0.25,
  "count": 32, "color": [88, 128, 86], "color_jitter": 22, "size_px": 26, "opacity": 0.72
}
EOF

# Soften harsh transitions (Lost & Found Edges)
/Users/zmg/Documents/brush/brush_cli.py smudge <<'EOF'
{
  "layer": "midground", "stage": "detail", "size_px": 20, "opacity": 0.55,
  "paths": [
    [[0.42, 0.35], [0.46, 0.42], [0.50, 0.48]]
  ]
}
EOF

# Inspect full canvas, grayscale value check, or zoomed region -> returns {"image_path": "..."}
/Users/zmg/Documents/brush/brush_cli.py inspect --no-guides
/Users/zmg/Documents/brush/brush_cli.py inspect --no-guides --grayscale --out sessions/value_check.png
/Users/zmg/Documents/brush/brush_cli.py region --x0 0.3 --y0 0.2 --x1 0.7 --y1 0.6

# Final export -> returns final_png, with_guides_png, timelapse_mp4, trace_json
/Users/zmg/Documents/brush/brush_cli.py layer props --name construction --visible false
/Users/zmg/Documents/brush/brush_cli.py finish --title my_painting --close
```

## 4. Pro Primitives & Physical Rendering (`Phase 1`)

- **`palette`**: Generate a harmonious color scheme (`warm_cool` / `complementary` / `split_comp` / `analogous`) and optionally enable `harmony_lock: true`.
- **`fill_shape`**: Clean, gapless closed-spline or ellipse fill (`smooth: true`, `feather_px`, solid or gradient). Great for silhouettes, sky, and clothing bases!
- **`selection`**: Set a feathered polygon/ellipse selection mask (`action: "set" | "invert" | "clear"`) so subsequent strokes/dabs/washes never bleed outside!
- **`light_volume`**: Auto-compute 3D distance-field normal lighting + rim light over a layer's silhouette.
- **`mix_mode: "pigment"`**: Use Kubelka-Munk subtractive pigment mixing on shadow/glaze layers (blue + yellow = green; clean warm-cool skin shadows).
- **`impasto` / `watercolor_bleed`**: Apply 3D oil-paint relief highlights or Curtis 1997 watercolor edge-darkening onto a layer.
- **`mix` (Real Oil Pigments)** & **`paint_load`**: Mix classic pigments (`titanium_white`, `ivory_black`, `burnt_umber`, `raw_umber`, `yellow_ochre`, `cadmium_yellow`, `cadmium_red`, `alizarin_crimson`, `ultramarine`, `cerulean_blue`, `viridian`, `sap_green`, `terracotta`) using Kubelka-Munk optics. Pass `"paint_load": 0.4` on strokes for natural dry-brush bristle fadeout at the tail!
- **`batch_script` (High-Density Painting in 1 Call!)**: Instead of writing 200 JSON strokes by hand, write a short sandboxed Python loop using `c.stroke(...)`, `c.dabs(...)`, `c.mix(...)`, `math`, and `random` to lay down 50–300 organic strokes in a single command!

```bash
~/.local/bin/brush-paint batch_script <<'EOF'
{
  "code": "col = c.mix({'ultramarine': 0.4, 'titanium_white': 0.5, 'burnt_umber': 0.1})\nstrokes = []\nfor i in range(40):\n    y = 0.65 + (i % 8) * 0.035 + random.uniform(-0.01, 0.01)\n    x0 = 0.15 + (i * 0.07) % 0.65\n    strokes.append({'points': [[x0, y, 0.5], [x0+0.06, y-0.005, 0.85], [x0+0.13, y+0.004, 0.3]], 'paint_load': 0.65, 'color': col})\nc.stroke('midground', 'impressionism', strokes, role='medium', size_px=12, opacity=0.72)"
}
EOF
```

