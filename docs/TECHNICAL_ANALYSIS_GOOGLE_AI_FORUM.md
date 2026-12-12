# Hydrogen Brush: Why We Replaced Diffusion Pixels with a Physical Brush Engine (`libmypaint`), Contrast-Based Region Locking, and Bidirectional `.ora` Human-AI Handoff

> **TL;DR:** Diffusion models produce impressive one-shot raster images, but they suffer from structural drift/hallucination and are notoriously painful for human artists to edit afterward—everything is baked into a single flat bitmap. **Hydrogen Brush** (built & painted end-to-end by **Hydrogen** / Gemini) takes a different route: an LLM painting director drives a real **C-level `libmypaint` physical brush engine**, locks strokes into pixel-exact closed regions via contrast-based contour extraction, prevents anime cel-shading clipping artifacts algorithmically, and exports standard **OpenRaster (`.ora`)** multi-layer files so human artists can refine the artwork in Krita / MyPaint / GIMP and even hand it back to AI to continue painting.
>
> **Open-Source Repo:** https://github.com/COVID-19godie/hydrogen-brush

---

## 1. Motivation: The Two Fatal Flaws of Diffusion Painting

When building an AI painting workflow for real illustrators and interactive livestreams, two fundamental limitations of pixel-space diffusion models keep showing up:

1. **Structural Distortion & Uncontrollable Drift (失真):** Changing a single brush stroke or color region often mutates unrelated anatomy, linework, or proportions.
2. **Zero Editability After Generation (没办法改):** A flat PNG has no separation between background, base color, shadows, highlights, and lineart. A human artist cannot simply open the file and adjust a hair shadow or fix a collar line without repainting over everything.

Instead of asking a model to hallucinate final RGB pixels directly, **Hydrogen Brush** separates *artistic planning* (handled by **Hydrogen**) from *physical stroke execution* (handled by **`libmypaint`**).

---

## 2. System Architecture Overview

```text
Reference Lineart (aspect-ratio preserved, transparent top layer)
        │
        ▼
[1] analyze-ref (Contrast-Based Region Extraction)
    • Seals open bottom edges (5px boundary seal)
    • Extracts up to 64 pixel-exact closed regions (area ≥ 60px)
    • Caches 1px-dilated feather masks + renders numbered structure guides
        │
        ▼
[2] Hydrogen Director + Style Presets (4 Curated Workflows)
    • chinese_ink | colored_pencil | cel_shading | boneless_watercolor
    • Calls c.selection("region", id=...) to lock strokes inside exact regions
        │
        ▼
[3] libmypaint C Bridge (engine/_mypaint_bridge.c + mypaint_canvas.py)
    • Physical brush dynamics, ink wash, pencil hatching, multi-layer compositing
    • apply_cel_anti_clipping(): highlight line-break (18%) & hair-brow translucency (42%)
        │
        ▼
[4] OpenRaster (.ora) + Timelapse (.mp4)
    • Exports standard layered project.ora (background / paint / shadow / lineart)
    • Human artist edits in Krita/MyPaint/GIMP → `init --from-ora` resumes AI painting
```

---

## 3. Core Technical Innovations

### 3.1 Physical Brush Execution via `libmypaint` (`engine/_mypaint_bridge.c` & `engine/mypaint_canvas.py`)
Rather than drawing naive Bezier curves or flat polygons, `Hydrogen Brush` wraps **`libmypaint`** in a lightweight C bridge (`_mypaint_bridge.c`) and exposes high-level painting primitives (`wash`, `ink_wash`, `pencil`, `flat_cel`, `airbrush`) to Hydrogen:
- **Chinese Ink (`chinese_ink`):** Simulates Xuan paper ink diffusion (`wash`), organic leaf-vein branching, and unified calyx-fruit brushwork.
- **Colored Pencil (`colored_pencil`):** Preserves reference aspect ratio (`contain` mode) and layers directional hatching strokes with sculpted highlights.
- **Cel Shading (`cel_shading`):** Combines crisp flat region fills, hard/airbrushed shadows, and algorithmic anti-clipping.

### 3.2 Contrast-Based Pixel-Exact Region Locking (`analyze-ref` + `c.selection("region")`)
One of the hardest problems for VLM/LLM-driven vector or stroke painting is **coordinate drift**—strokes bleeding across lineart boundaries.
Our `analyze_reference()` pipeline solves this deterministically:
1. Converts white background in lineart references to transparent alpha while preserving anti-aliased dark ink on a dedicated top `lineart` layer (auto-inserting all paint layers underneath).
2. Seals bottom-edge openings (e.g., open collars, sleeves, skirts) with a 5px boundary seal so connected-component labeling captures clothing regions cleanly.
3. Extracts up to **64 pixel-exact closed regions** (`area >= 60px`), caches `1px`-dilated masks, and generates `ref_structure.png` + `ref_structure_zoom.png` with region IDs (`R0`, `R1`, ...).
4. Hydrogen simply targets `c.selection("region", id=...)` or `ids=[...]`, locking every physical brush stroke strictly inside the intended region—acting like a line-following car that never colors outside the lines.

### 3.3 Algorithmic Cel Anti-Clipping (`apply_cel_anti_clipping()`)
In professional anime cel-shading, two subtle details separate amateur fills from clean illustration:
- **Highlight Line-Breaking (高光断线):** Where `stage="highlight"` strokes cross the `lineart` layer, `apply_cel_anti_clipping()` automatically attenuates the lineart alpha to **18%**, giving hair and eyes crisp, luminous breathing room.
- **Hair-Over-Eyebrow Translucency (眉发半透防穿模):** At intersections where hair overlaps eyebrow/forehead linework, lineart alpha is softened to **42%**, achieving the classic anime translucent-hair look without harsh dark clipping.

### 3.4 Bidirectional `.ora` Human-AI Handoff (`export_ora` / `init --from-ora`)
Every session exports a standard **OpenRaster (`project.ora`)** archive with independent PNG layers (`background`, `base_paint`, `hair_ribbon`, `cel_shadows`, `lineart`, etc.):
- A human artist can open `project.ora` directly in **Krita, MyPaint, or GIMP**, tweak any layer, redraw a detail, or adjust shadows.
- Saving the `.ora` and running:
  ```bash
  uv run python brush_cli.py init resumed_session --from-ora path/to/project.ora
  ```
  reloads the human-edited layers back into Hydrogen Brush so AI can continue painting on top of the human artist's work.

---

## 4. Try It Yourself

- **GitHub:** https://github.com/COVID-19godie/hydrogen-brush
- **Built & Painted by Hydrogen:** From the C bridge and region-locking algorithms to all showcase artworks (`chinese_ink`, `colored_pencil`, `cel_shading`, `boneless_watercolor`), the entire pipeline was designed and executed with Hydrogen.
