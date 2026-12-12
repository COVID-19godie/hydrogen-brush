# Style Guide: `boneless_watercolor` (没骨水彩)

> Paper, palette & base layers (`wet_underwash` → `mid_glaze` [pigment] → `focal_darks` → `highlights`) are auto-created by `init --style boneless_watercolor` (`[250, 247, 240]`, `watercolor`, `grain=0.45`). Add extra wash/glaze layers via `layer create` for complex scenes.

## Allowed Brushes (Only Use These)
- `smudge_paint` (`8–48px`): soft color blending & wet transitions
- `blend_paint` (`12–60px`): sheer glazes (~25% opacity)
- `calligraphy` (`4–18px`): tapered leaf & petal strokes along midribs
- `pencil` (`<= 3.0px`): fine focal accents only (hide `construction` before `finish` — no stiff dark outlines!)
- `dry_brush` (`<= 3.5px`): crisp dry texture accents
- `eraser`: lift paper highlights

## Painting Workflow
1. **Large Volumes**: Use `c.selection('set', points=..., feather_px=1.2)` + `wash` or `smudge_paint` for smooth 3D gradients.
2. **Leaves & Petals**: Paint each with tapered directional `stroke`s along its midrib — **never drop round `dabs` blobs onto small shapes**.
3. **Wet Edges & Finish**: Clear selection, apply subtle `watercolor_bleed` (`bleed_px=1.5`), hide `construction`, then `inspect` & `finish`.

## QA Focus
- Keep `light_ratio <= 0.86`, `dynamic_range >= 65.0`, `oversaturated_ratio <= 0.15`.
- Balance crisp focal darks/highlights against soft wet transitions (lost & found edges).
