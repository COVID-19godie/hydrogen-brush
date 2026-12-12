# Style Guide: `chinese_ink` (国风墨韵 · 总纲)

> Paper, five-ink palette & base layers (`far_wash` → `mid_ink` → `focal_ink` → `accents_seal`) are auto-created by `init --style chinese_ink` (`[244, 238, 224]` Xuan paper, `watercolor`, `grain=0.38`, keep 45%–65% 留白). Add extra ink/mist layers via `layer create` for complex scenes.
>
> **按题材只多读 1 份子技法文件**：
> - 写意人物 → [xieyi_figure.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/chinese_ink/xieyi_figure.md)
> - 工笔/白描 → [gongbi_baimiao.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/chinese_ink/gongbi_baimiao.md)
> - 山水皴法 → [shanshui_cunfa.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/chinese_ink/shanshui_cunfa.md)
> - 花鸟没骨 → [huaniao_mogu.md](file:///Users/zmg/Documents/brush/skills/brush-painter/styles/chinese_ink/huaniao_mogu.md)

## Allowed Brushes (Only Use These)
- `c.ink_wash(...)`: **mandatory** for large ink washes, gradients, and 破墨 (never dot-stamp with large round brushes!)
- `calligraphy` (`2.5–7.5px` line / `16–24px` side-brush): nail-head start (`0.85 -> 0.55 -> 0.15` rat-tail lift)
- `pencil` (`<= 2.0px`): fine hair, bamboo joints, iron-wire lines, seal
- `dry_brush` (`<= 3.5px`): flying-white (飞白) dry texture
- `smudge_paint`: gentle local ink softening
- `eraser`: lift crisp highlights

## QA Focus
- `sat_mean <= 48.0` (ink-first, max 1–2 poetic accent colors: indigo/ochre/cinnabar).
- `dynamic_range >= 85.0` (ensure charred ink `jiao_mo` `[20,22,23]` anchors), `light_ratio <= 0.92`.
