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
- 读取最后一行 JSON。keep 表示有推荐批次，目检后决定是否使用 output 工程。review 表示没有推荐批次，保留原稿并复审。两种结果都返回 review_required=true，由画师判断作品完成度。历史零模型基准仍用 stop 标记本轮无推荐。
- 无需阅读逐笔数据。只有排查原因时才打开 report.json。

## 多步试画

保留单步竞争和局部重试。每批再用最多 128 条专属中心线（没有时用原路径）试一套预设工序。薄罩后可接羽化、干擦、碎色或厚涂；湿底后可接湿画或湿画再刮画。所有工序在同层连续执行，使用同组路径。中间评分只记录，最终画面相对起始底画通过验收且胜过最佳单步才会采用。某一步未落笔就撤回整组，异常也会恢复画布。历史见 sequences，未完成的工序见 incomplete。

加 --single-only 可关闭组合，--control 和 --shared-only 也会关闭组合。--rules-only 不试平头笔单步对照，湿底仍可使用平头笔。组合增加试画成本，预算限制起始候选数量。当前工序是固定组合，未进行任意多步搜索。

## 逐项技法规格、禁用条件与停笔回退

### 1. 七种油画技法逐项说明

| 技法 | 底层笔刷 | 必需输入与前置条件 | 预期效果 | 禁用 / 无效情况 |
|---|---|---|---|---|
| `scumbling`（干擦） | `oil_dry` | `points`（≥2 点）、`color`、`size_px`、`opacity`；建议已有干底图层 | 浅色低载量轻擦粗糙表面，露出亚麻布纹与底层色 | 湿底厚层上易混浊；大面积平涂遮盖底色时禁用 |
| `glazing`（罩染） | `oil_flat` | `points`（≥2 点）、`color`、`size_px`、`opacity`；需干底图层 | 透明薄罩微调色调，保留底层结构与肌理 | 湿底易被搅浑；色差过大时禁止单次厚罩覆盖 |
| `impasto`（厚涂） | `oil_impasto` | `points`（≥2 点）、`color`、`size_px`、`opacity`；亮部脊线区域 | 高载量堆出带刷束脊线的厚涂高光，受光产生凹凸明暗 | 禁止用于大面积铺底或平缓暗部；勿在极细轮廓线上厚堆 |
| `broken_color`（碎色） | `oil_flat` | `points`（≥2 点）、`color`、`size_px`、`opacity`；草地/树叶/反光区 | 将一条中心线拆为冷暖短笔，保留笔触间隙与底色呼吸感 | 需平滑渐变或锐利硬边轮廓时禁用 |
| `feathering`（羽化） | `oil_flat` | `points`（≥2 点）、`color`、`size_px`、`opacity`；人物/明暗交界线 | 沿轮廓轻扫且两端收锋，柔和过渡边缘 | 禁止在五官关键边界或高对比硬边上反复涂抹 |
| `sgraffito`（刮画） | `oil_knife` | `points`（≥2 点）、`size_px`、`opacity`；**同层必须已有未干颜料** | 仅推开同层湿颜料形成刻线，不添加新颜色 | **空层、已干燥图层禁用（无任何效果）**；跨图层无效 |
| `wet_on_wet`（湿画） | `oil_flat` | `points`（≥2 点）、`color`、`size_px`、`opacity`；**同层建议已有湿颜料** | 叠色时携带少量同层底色（Kubelka-Munk 近似），连接平缓过渡 | 空层或全干层退化为普通铺色；高频锐利细节区禁用 |

### 2. 停笔条件与失败回退机制

1. **自动推荐条件（`engine/techniques/decision.py:verdict`）**：
   - `global_gain > 0`（全图 RGB MAE 必须下降）
   - `local_gain >= 0.005`（局部 RGB 改善量达到阈值）
   - `edge_gain >= 0`（全图边缘 F1 不得下降）
   - `texture_gain >= 0`（区域纹理误差不得上升）
   - `direction_gain >= 0`（区域笔触方向误差不得上升）
   - 任一项不满足时不自动推荐。画室 trial-region 仍在副本上展示有实际落笔的最高分备选，并返回 review_reason。keep 是推荐意见。pending 为真时须明确 accept 或 rollback，原画布发生变化须重新预览。无落笔时 recommendation 为 no_candidate。
2. **单轮重试上限与复审**：
   - ≥30 条路径批次全落选时，最多对非空真子集重试 1 次（`retry_input` 记录重试数）；重试后继续遍历本轮剩余候选。禁止在相同输入与参数下无限重试，结束试画后可改用其他笔路、区域或技法。
3. **多步组合原子回退（`engine/techniques/sequences.py:evaluate` / `restore`）**：
   - 组合试画（最多 128 条中心线）中，只要任一步未落笔（`drawn == 0`）或抛出异常，立即通过 `restore(canvas)` 撤销本轮全部 `_undo_stack` 并恢复 `cached_rgba`，确保源工程零污染。
