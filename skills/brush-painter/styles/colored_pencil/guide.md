# Style Guide: `colored_pencil` (彩铅叠色)

> Paper, palette & base layers (`warm_underlayer` → `mid_hatching` → `deep_shadow` [multiply] → `burnish_highlight`) are auto-created by `init --style colored_pencil` (`[250, 247, 241]`, `watercolor`, `grain=0.45`). Add extra layering/detail layers via `layer create` for complex scenes.

## Allowed Brushes (Only Use These)
- `pencil` (`1.5–4.5px`): translucent light-to-dark layering & contours
- `charcoal` (`<= 6.0px`): toothy paper grain texture
- `smudge_paint`: gentle burnishing of focal midtones
- `eraser`: lift crisp specular highlights & fine whiskers

## Painting Workflow
1. **Light-to-Dark Layering**: Build translucent form with directional curved `hatch` and `pencil` strokes following 3D surface curvature, letting paper tooth show through light tones.
2. **No Pure Black Shadows**: Never use `[0, 0, 0]` — layer cool `violet_shadow`, `dark_sepia`, or `deep_olive` over warm bases.
3. **Burnish & Lift**: Gently burnish focal midtones with `smudge_paint`, lift highlights with `eraser`, then `inspect` & `finish`.

## QA Focus
- `dynamic_range >= 60.0`, `luma_std >= 18.0`, `oversaturated_ratio <= 0.14`.
- Verify directional hatching follows 3D curvature and paper grain remains visible in mid-light areas.
