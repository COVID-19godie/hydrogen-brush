# 多束油画笔 oil_bristle

在无风格限制的 MyPaintCanvas 或画室脚本中使用。保留旧笔刷与阶段规划默认值。某些风格的 allowed 清单会触发笔刷回退，请检查 pop_brush_warnings()。

```python
c.stroke("paint", "oil_bristle", [{
    "points": [[0.1, 0.4, 0.8], [0.5, 0.3, 0.95], [0.9, 0.45, 0.7]],
    "size_px": 48, "color": [34, 80, 105], "opacity": 0.9,
    "bristle_count": 28, "paint_load": 0.65, "seed": 20, "taper": False
}])
```

直接调用画布时用 draw_brush_strokes("paint", "detail", "oil_bristle", strokes, capture_every=0)。笔束数量取 1 至 64，默认按直径每 1.5 px 一束取整上调。seed 控制束间差异。载量按笔重置，范围 0 到 1。满载在满压力下平均可走约 12 个笔径。各束容量和亮度有轻微差异，压力改变铺开宽度及单位距离消耗。余料不足时，用画布空间的周期函数近似接触断续。此实现没有湿颜料交换、真实厚度或独立弹性毛丝。单笔计数代表主路径，耗时会随子路径数量增加。

## 复测

先按 examples/oil_benchmark.md 生成原尺寸 focus.ora。以下两个输出目录须尚不存在。

```sh
.venv/bin/python -m examples.oil_tuft_trial reference.png sessions/monet_native sessions/test_fill
.venv/bin/python -m examples.oil_tuft_trial reference.png sessions/monet_native sessions/test_edges --edge
.venv/bin/python -m pytest -q tests/test_oil_bristles.py
```

试笔卡从上到下为 blend_paint、新笔满载、65%、35%、空载。两种笔刷在每项实验中共享同一组路径、颜色、压力、载量输入。旧笔的载量通过压力衰减起效。raw.ora 记录未经筛选的新笔刷，filtered.ora 重新执行筛选后留下的完整路径。评分基于批量试画后路径周围 RGB 误差和梯度幅值误差的改善，梯度项系数 0.32。重叠路径间可能互相影响。纹理误差是灰度图与 1.4 px 高斯模糊之差的绝对值经 5 px 高斯平滑后，与原图相同统计量的平均绝对偏差，不能代表艺术品质。

本轮在完成的画上增加一层，未重新规划原画。补色 846 条路径的原始对照中，新笔的 RGB MAE 7.477，高于旧笔 7.412。沿边缘 5849 条路径的新笔未筛选时边缘改善但 RGB MAE 升至 7.524。保留 2287 条后 RGB MAE 7.416、边缘 F1 0.745、纹理误差 3.122。筛选参数在本图调整过，不能推广为所有画面的收益。建议先用作可关闭的局部肌理层。
