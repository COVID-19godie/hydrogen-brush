# 油画技法的按需调用

先运行 `.venv/bin/python brush_cli.py techniques`。需要某一项时，例如运行 `.venv/bin/python brush_cli.py techniques scumbling`。查询不启动画室，也不加载其他技法实现。返回短说明和脚本调用形式。已有画室进程需要重新启动才能加载新脚本接口。

## 直接画一笔

在画室脚本中使用如下调用，直接模式按指定技法落笔，不自动审稿。

```python
strokes = [dict(points=[[.12,.3,.8],[.33,.24,.92],[.54,.27,.7]],
                size_px=28, color=[205,191,159], opacity=.7)]
c.technique('clouds','scumbling',strokes)
```

每条中心线至少两个归一化坐标点。建议明确提供 color、size_px、opacity，技法会调整笔径、载量和透明度。碎色可把一条中心线拆为两笔。湿画与刮画需要在已有湿颜料的图层工作。刮画没有新增颜色。厚涂调用独立油画内核，不依赖旧浮雕滤镜。

## 自动复审

```sh
.venv/bin/python -m examples.oil_techniques reference.png sessions/monet_structure sessions/new_tech
```

输入为已完成结构精修的目录，包含 review.ora、labels.png 和 regions.json。要求参考图与底画对齐，脚本只检查尺寸。输出目录必须为新目录。默认以 8500 条候选中心线为上限，可用 --budget 更改。加 --rules-only 仅试推荐技法，加 --control 仅试普通平头笔。使用不同输出目录，保留各组结果。输出 painting.png、painting.ora、report.json。

自动流程只在专用画布上试画，保留源工程。先冻结候选路径，然后按区域和技法分批。每批回到同一底画比较原路径平头笔、原路径推荐技法和专属路径推荐技法。局部 RGB 平均绝对误差至少降低 0.005 且全图误差下降，同时全图边缘 F1、区域纹理和区域方向误差均不得变差。合格者按局部 RGB 改善量 + 区域纹理改善量 + 100 × 全图 F1 增量 + 10 × 区域方向误差改善量排序。权重为经验值。至少 30 条路径的批次全部落选时，优先选取试画后中心附近 9×9 范围内颜色、纹理及方向同时改善的路径。如果没有候选，再筛选远离轮廓且缺少纹理的路径。仅对非空真子集重试，最多重试一次。报告用 initial_trials 保存首轮，retry_input 记录重试路径数。湿画与刮画优先使用 04 accents，其他笔触放在 06 technique 层。若没有 04 accents，则选择最上方含油画数据的图层。

边缘使用 Canny 60/160，匹配容差为 2 像素。纹理指标 texture_mae 比较灰度图减去高斯模糊（σ 为 1.4 像素）后的绝对值在 7×7 邻域内的均值，越小越接近参考图。它衡量局部细节强度，无法直接判断笔触方向。方向误差 direction_error 用局部梯度的结构张量比较纹路方向和一致性，越小越好。反向行笔视为相同方向。它也会响应物体轮廓，不能反推真实笔顺。区域外的纹理不参与该批决策。

湿画从接触点逐像素取三通道吸收散射比，以接触量、湿度、不透明度和膜厚的饱和函数加权。厚度为 0.1 时供色因子为一半。开启携色时，湿底会同时影响笔尖后续携色与接触处的新色。新色越厚，局部底色影响越弱。采用 2% 的反射率下限缓解少量纯黑导致的过暗。此近似不扣除底层体积。

## 自动运笔

自动复审默认从同一批误差位置重新规划。加 `--shared-only` 只用原路径，方便对照。直接调用 `c.technique` 仍沿手工指定的路径绘制。每次只加载选中技法的规划器。

| 技法 | 取点和走势 |
|---|---|
| 厚涂 | 选择偏暗的高光脊线，短距离加压 |
| 干擦 | 在需要提亮的纹理峰值轻扫 |
| 罩染 | 优先平缓的偏色区，放宽并拉长路径 |
| 碎色 | 在色差集中的位置安排成对短笔 |
| 羽化 | 沿明暗交界收锋 |
| 刮画 | 在过亮的湿厚层上寻找刀路 |
| 湿画 | 在有湿颜料的平缓过渡区连接颜色 |

所有长度按当前画布像素计。规划器从候选中心附近找起点，沿纹路向两侧探测，遇到区域边界或明度突变时停止，输出三点路径。无有效路径时跳过该项。候选上限约束初始位置数，试画次数和实际落笔数另计。报告的 planner 字段标明 shared 或 specialized，paths 为该次试画使用的中心线数。重试仍由原路径的试画结果筛选位置，再重新规划。

## 按任务定位代码

| 需要改什么 | 仅需先读 |
|---|---|
| 单项笔势与物理参数 | engine/techniques/技法名.py |
| 单项自动运笔 | engine/techniques/planners/技法名.py |
| 注册与调用 | engine/techniques/__init__.py |
| 选择规则、阈值 | engine/techniques/decision.py |
| 区域与候选分组 | engine/techniques/proposals.py |
| 湿画取色 | engine/oil_pigment.py |
| 纹路方向 | engine/techniques/direction.py |
| 边缘、纹理与重试筛选 | engine/techniques/quality.py |
| 试画、撤销与保留 | engine/techniques/trial.py |
| 实验参数、输入输出 | examples/oil_techniques.py |

要添加技法，建立含短说明、BRUSH、paths(stroke) 的单文件，在 INDEX 注册，按需更新选择规则，运行 tests/test_techniques.py。无需把实现复制到项目入口。

## 小模型操作卡

已有分区底画时，指定原图、底画目录、新输出目录即可。可选区域名见底画目录的 regions.json。不指定区域时处理全画。

```sh
.venv/bin/python -m examples.oil_techniques reference.png sessions/monet_structure sessions/face_review --region face --goal contours
```

- 默认 balanced 均衡。contours 优先保轮廓，texture 优先保纹理和方向。仅调整合格方案间的排序，所有验收底线不变。
- 读取最后一行 JSON。keep 表示有改善，可使用 output 工程。stop 表示没有合格批次，保留原稿，不重复运行相同条件。
- 无需阅读逐笔数据。只有排查原因时才打开 report.json。

## 多步试画

保留单步竞争和局部重试。每批再用最多 128 条专属中心线（没有时用原路径）试一套预设工序。薄罩后可接羽化、干擦、碎色或厚涂；湿底后可接湿画或湿画再刮画。所有工序在同层连续执行，使用同组路径。中间评分只记录，最终画面相对起始底画通过验收且胜过最佳单步才会采用。某一步未落笔就撤回整组，异常也会恢复画布。历史见 sequences，未完成的工序见 incomplete。

加 --single-only 可关闭组合，--control 和 --shared-only 也会关闭组合。--rules-only 不试平头笔单步对照，湿底仍可使用平头笔。组合增加试画成本，预算限制起始候选数量。当前工序是固定组合，未进行任意多步搜索。
