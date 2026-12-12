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

自动流程只在专用画布上试画，保留源工程。先冻结候选路径，然后按区域和技法分批。每批回到同一底画比较推荐技法与平头笔。局部 RGB 平均绝对误差至少降低 0.005 且全图误差下降，同时全图边缘 F1 和区域纹理误差均不得变差。合格者按局部 RGB 改善量 + 区域纹理改善量 + 100 × 全图 F1 增量排序。权重为经验值。至少 30 条路径的批次全部落选时，从原路径中筛选中心点距原图和当前画面边缘均超过 4 像素且缺少纹理的真子集，最多重试一次。报告用 initial_trials 保存首轮，retry_input 记录重试路径数。湿画与刮画优先使用 04 accents，其他笔触放在 06 technique 层。若没有 04 accents，则选择最上方含油画数据的图层。

边缘使用 Canny 60/160，匹配容差为 2 像素。纹理指标 texture_mae 比较灰度图减去高斯模糊（σ 为 1.4 像素）后的绝对值在 7×7 邻域内的均值，越小越接近参考图。它衡量局部细节强度，无法直接判断笔触方向。区域外的纹理不参与该批决策。

湿画从接触点逐像素取三通道吸收散射比，以接触量、湿度、不透明度和膜厚的饱和函数加权。厚度为 0.1 时供色因子为一半。此近似只影响携色，不扣除底层体积。

## 按任务定位代码

| 需要改什么 | 仅需先读 |
|---|---|
| 单项笔势与物理参数 | engine/techniques/技法名.py |
| 注册与调用 | engine/techniques/__init__.py |
| 选择规则、阈值 | engine/techniques/decision.py |
| 区域与候选分组 | engine/techniques/proposals.py |
| 湿画取色 | engine/oil_pigment.py |
| 边缘、纹理与重试筛选 | engine/techniques/quality.py |
| 试画、撤销与保留 | engine/techniques/trial.py |
| 实验参数、输入输出 | examples/oil_techniques.py |

要添加技法，建立含短说明、BRUSH、paths(stroke) 的单文件，在 INDEX 注册，按需更新选择规则，运行 tests/test_techniques.py。无需把实现复制到项目入口。
