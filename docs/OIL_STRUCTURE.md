# 结构引导的油画规划

在项目根目录运行。需要已有的 FastSAM 权重、视觉依赖和物理笔刷环境。第一条命令需要一个尚未创建的输出目录。第二条命令的最后一个参数为相同参考图和尺寸下的旧版对照目录，读取其中的 oil.png，只用于评分。重复运行第二条命令会覆盖 review 文件。

```sh
.venv/bin/python -m examples.oil_from_blank reference.png sessions/new_structure --push .28 --elasticity .75 --regions examples/monet_regions.json
.venv/bin/python -m examples.oil_region_review reference.png sessions/new_structure sessions/monet_dynamics
.venv/bin/python -m pytest -q tests/test_oil_structure.py
```

省略 --regions 可使用原有规划器。每张新参考图应有自己的区域配置。FastSAM 负责形状，AI 或用户负责赋予区域含义。坐标是左上角为原点的归一化值。重叠处后声明的区域优先。

- point 选取覆盖该点的最小分割区域。落空时换定位点或改用 box。用 segments.png 核对自动分割，regions.json 记录定位结果，labels.png 是整数标签图。
- box 为左、上、右、下边界。line 由起点、终点给出，width 是短边比例。direction 是画布坐标系中的角度，向右为零，向下为正。radial 另需 origin。
- 支持 generic、sky、figure、cloth、grass、radial、detail、line。前两轮大笔铺底不分区域，17 px 及以下结合局部结构张量与区域方向，调整笔长、弯曲度、优先级和笔径。跨界候选扣分，无法保证主流程中每笔完全在掩码内。
- 局部复审对 cloth、detail 和 line 用硬选区追加低厚度笔触，只保留区域及全图 RGB 平均绝对误差都降低的批次。区域评分按最终互斥掩码计算，面部框含少量背景。当前接入 Python 规划器及实验命令，未增加 HTTP 接口。

## 莫奈 724 × 900 单图验证

| 阶段 | 保留笔数 | 全图 RGB MAE | 边缘 F1 | 女主人公面部 MAE | 男孩面部 MAE | 裙摆 MAE |
|---|---:|---:|---:|---:|---:|---:|
| 旧动力学版 | 29317 | 7.589 | 0.8281 | 6.750 | 8.658 | 6.594 |
| 结构引导 | 29872 | 7.519 | 0.8216 | 5.932 | 7.325 | 6.479 |
| 再加局部复审 | 33100 | 7.338 | 0.8224 | 3.886 | 5.550 | 5.038 |

各阶段候选预算与旧版一致，复审额外保留 3228 笔。局部改善来自结构引导与额外笔触两部分。边缘 F1 有所下降，不宜据此推广到所有绘画主题。ORA 回读与 PNG 最大通道差为 1。
