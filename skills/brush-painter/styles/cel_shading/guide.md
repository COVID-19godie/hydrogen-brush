# Style Guide: `cel_shading` (赛璐珞平涂)

> Smooth paper, anime palette & base layers (`base_color` → `cel_shadow` [multiply, clip] → `rim_highlight` [screen, clip] → `fx_accents`) are auto-created by `init --style cel_shading` (`[252, 252, 255]`, `paper_style="none"`, `grain=0.0`). Add extra character/prop/effect layers via `layer create` for complex scenes.

## Allowed Brushes (Only Use These)
- `calligraphy`: crisp flat base fills & sharp 2-tone cel shadows
- `smudge_paint`: smooth high-saturation color fills
- `pencil` (`1.4–2.6px`): clean varied-pressure lineart accents
- `eraser`: sharp hair-shine bands & eye catchlights

## Painting Workflow
1. **Preserve Lineart**: Load genga with `reference -j '{"image_path":"/abs/path/genga.png","mode":"lineart"}'` so crisp ink sits on top `lineart` layer; paint all color layers underneath.
2. **Region-Locked Flat Fills**: Read `ref_structure.png` (`R0..R63`), then use `c.selection('region', ids=[...], feather_px=0.4)` + `wash` / `calligraphy` for 0-spill fills.
3. **2-Step Cel Shadows & Rim Lights**: Paint crisp hue-shifted shadows (never muddy gray/black!), add `calligraphy` / `eraser` highlights, inspect with `region --region-id <id> --grid`, then `finish`.

## QA Focus
- `outside_selection_ratio` near `0.0`; `oversaturated_ratio <= 0.25`.
