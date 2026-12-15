---
id: exp-lineart-leaks-and-regions
title: 线稿漏色与按图类型选择分区抠图方法
category: troubleshooting
medium: all
tags: [线稿, 断线, 漏色, 分区, 抠图, analyze-ref, selection]
status: active
helpful: 0
skipped: 0
created: 2026-12-13
updated: 2026-12-13
author_ai: seed
source_session: skill_migration
---

## 触发场景
铺底色时发生串色/漏色，或者对不同类型参考图（纯线稿、带底色插画、照片）不知该用哪种分区或抠图方法。

## 适用条件
使用 `analyze-ref` 或 `selection` 进行分区铺色与局部遮罩提取时。

## 建议做法
1. 线稿模式开画前先跑 `lineart-check` 诊断断线与漏区风险，有缺口先补边界再铺色。
2. 纯线稿/细发丝/衣褶：`analyze-ref --method trapped_ball`；漏掉的细发丝/睫毛用 `c.selection("roi_sam", bbox=..., points=...)` 局部点选。
3. 带底色插画/照片：`analyze-ref --method color_regions`，局部同色块用 `c.selection("color_seed", x=..., y=..., tol=18)`。
4. 人物/物体前景与飘逸发丝抠图：`c.selection("fg_matte", refine_hair=True)`（`invert=True` 可选背景）。

## 已知边界与反例
- 无明确闭合线稿的写意水墨或纯自由创作无需强行跑 `lineart-check`。
- 仅作参考建议，画师可根据画面需要自由取舍。
