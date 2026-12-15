---
id: exp-portrait-features-drift
title: 五官或手部反复修正越改越歪时先退回结构定位
category: troubleshooting
medium: all
tags: [五官, 眼睛, 手部, 肖像, 局部修正, 结构]
status: active
helpful: 0
skipped: 0
created: 2026-12-13
updated: 2026-12-13
author_ai: seed
source_session: artist_guide
---

## 触发场景
五官、眼神或手部等局部反复修正 2 次以上仍显歪斜、比例失调、僵硬或越改越脏。

## 适用条件
人物肖像、半身像或手部特写，不限媒材（油画、水彩、线稿上色均适用）。

## 建议做法
1. 停止在原图层继续叠加细笔，先用 `inspect --no-guides` 缩小看整体头肩比例与外轮廓，再结合 `region --grid` 核对局部坐标。
2. 若当前图层已堆叠过脏，用 `undo` 回退到结构干净的节点，或新建草稿/辅助层重新标出中轴线、眉眼透视线与指节外包络。
3. 先用大块暗面定出眼眶、鼻底或手掌体积，确认眼神光与朝向后再补睫毛与轮廓细节。

## 已知边界与反例
- 印象派远景或逆光剪影人物（如脸部整体落在阴影中）是有意概括五官，不应强行细化五官轮廓。
- 仅作参考建议，画师可根据画风自由决定取舍。
