---
name: brush-painter
description: Use the local MyPaint physical brush daemon via brush_cli.py to paint multi-layer artwork, inspect intermediate PNGs, and export final.png + timelapse.mp4 + project.ora.
---

# Physical Brush Painting (`brush_cli.py`)

Canvas daemon: `/Users/zmg/Documents/brush/brush_cli.py` (`127.0.0.1:18923`).
Coordinates: normalized `0.0..1.0` (`(0,0)` top-left). Colors: `[R, G, B]` (`0..255`).

## 1. 核心绘画原则

- **质量与自主判断优先**：画师拥有完全的审美与流程决策权，自主决定审稿时机、局部放大尺度、精修轮次、技法取舍及何时收尾，不被固定阈值或机械流程限制。
- **从大到小**：Broad → Medium → Fine 分层推进；大形与连续轮廓使用 `stroke` / `wash`，`dabs` 仅用于树叶、花朵、高光等局部点状肌理。
- **整洁导出**：`finish` 前隐藏 `construction` 辅助层；作品归档目录为 `sessions/<ai>/<session>/`。

## 2. 核心原语（默认常用）

1. **开画**：`init --ai <name>`、`reference`（可选 `--style`：`boneless_watercolor` / `chinese_ink` / `colored_pencil` / `cel_shading`）。
2. **作画**：`layer`、`wash`、`stroke`、`dabs`、`smudge`、`batch_script`、`undo`。
3. **看图与收尾**：`checkpoint`（全图）、`region`（局部裁剪）、`finish --title <name> --close`。

## 3. 可选扩展（按需使用，非强制）

- **参考分析与自动规划**：`analyze-ref`、`plan-strokes`、`trial-region`、`technique`（油画技法参数可用 `brush_cli.py techniques [name]` 查阅）、`qa-log`。
