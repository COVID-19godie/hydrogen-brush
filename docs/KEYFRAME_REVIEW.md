# 临摹关键帧审稿

一次视觉决策指一次向模型发送图像。本地保存、指标计算和同一批次内的笔触都不计为视觉决策。
默认按下表从上到下执行。相邻阶段若没有可见变化，沿用前一结论。不要把缓存路径当成模型已经看过的证据。

| 阶段 | 触发 | 发送内容 | 决策 |
| --- | --- | --- | --- |
| reference | 必选 | 参考图缩略图和分析摘要 | 选构图、色调与分区 |
| blockin | 必选 | 底画全景缩略图 | 确认大形和明暗 |
| shape | 结构有变化时 | 塑形全景缩略图 | 选择重点区域 |
| repair | 有局部缺陷时 | 一张局部图 | 保留、返修或回退 |
| final | 必选 | 隐藏辅助层后的整幅预览 | 核查整体，记录 QA 后导出 |

## 执行

1. 先确定上述 3～5 个阶段。以 batch_script 完成同阶段笔触。checkpoint 只在本地保存，下一次可能覆盖同名文件。
2. 需要整图决策时先执行 inspect --no-guides，在本地提取 qa_metrics.warnings 和四组状态，再执行 checkpoint --stage 阶段名。只发送 checkpoint 返回的 snapshot_png 和摘要，不重复发送 inspect 原图。最终必须查看全画幅，不能用局部代替。
3. 每次审稿后执行 qa-log --stage 阶段名 --verdict pass。发现问题时改用 warn 或 fail，填写 --issue 与 --repair。额外看图必须在 --issue 记录具体原因和位置，并在 README 单列。最终未通过则修复后重审。
4. 通过后执行 finish，检查导出文件、统计与评测报告。保留真实模型用量，未测项标注未测。

下面的本地筛选函数供调用脚本使用。只在有返回值时查看对应图像，阶段名在每幅作品内去重。参考图路径取分析预览，整图路径取 checkpoint，局部路径取 region。

```python
def review_frame(stage, preview, qa, seen, *, reason=""):
    if stage not in {"reference", "blockin", "shape", "repair", "final", "extra"}:
        return None
    if stage == "extra" or stage in seen:
        if not reason.strip():
            return None
    if not preview:
        raise ValueError("缺少审稿预览")
    seen.add(stage)
    return {"stage": stage, "preview": preview, "reason": reason,
            "groups": {k: v["status"] for k, v in qa.get("qa_groups", {}).items()},
            "warnings": qa.get("warnings", [])}
```

固定回放包含读图、12 次批次存档和终验。逐次看图共 14 次，按需选帧为 3～5 次。运行
`.venv/bin/python -m pytest -q tests/test_keyframe_review.py` 复核。该计数是策略回放，未计量模型 Token。

## 局部返修选区规则（region）

1. **已有选区优先，不重复发送整图**：`repair` 阶段优先使用现有 `brush_cli.py region`，不依赖 `TOOL-001`。有掩膜 ID 时优先 `region --region-id <ID>`，无 ID 时使用归一化坐标 `--x0 --y0 --x1 --y1`。
2. **默认原尺寸无损裁剪（`--out-dim 0`）**：局部预览与 `checkpoint.png` 均默认保持**原尺寸无损 PNG**，不做 WebP 有损压缩或强制缩放；仅在画师显式指定 `--out-dim` 时才缩放。
3. **边缘裁剪与定位核对**：归一化坐标越界 `[0, 1]` 时由 `render_region` 自动夹紧到画布边界；记录返回的 `bbox` 与输出像素尺寸，核对前后裁剪定位一致。
4. **无有效选区与全局构图变化回退全图**：
   - 找不到 `region_id`、掩膜为空或未提供有效局部区域时，**回退全图预览**（`checkpoint --stage repair`），并在 `qa-log --issue` 标明原因（如 `"无有效选区，回退全图"`）；
   - 本次返修涉及跨区结构、透视或整体明暗构图变化时，**回退全图预览**并标明原因（如 `"全局构图变化，回退全图"`）。
5. **终验必须检查全图**：`final` 阶段必须使用隐藏辅助层后的整幅预览，不得用局部 `region` 替代。运行 `.venv/bin/python -m pytest -q tests/test_region_review.py` 验证选区 ID、边缘裁剪、无效选区/全局变化回退与前后像素对比。

```python
def select_repair_view(*, region_id=None, bbox=None, global_change=False, out_dim=0, reason=""):
    if global_change:
        return {"mode": "full", "reason": reason or "全局构图变化，回退全图"}
    if region_id is not None:
        return {"mode": "region", "region_id": region_id, "out_dim": out_dim, "reason": reason}
    if bbox is not None and len(bbox) == 4:
        x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in bbox]
        if x1 > x0 and y1 > y0:
            return {"mode": "region", "bbox": (x0, y0, x1, y1), "out_dim": out_dim, "reason": reason}
    return {"mode": "full", "reason": reason or "无有效选区，回退全图"}
```

