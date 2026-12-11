# 2D 结构梯度光效与分材质渲染系统 (`engine/lighting.py`)

Hydrogen Brush 的光效系统采用 **「AI 定大方向 + 本机轻量模型理解结构 + 弹性 Rules 落地」** 三层架构，替代传统的“让大模型用笔刷盲猜明暗”或“生硬球面浮雕滤镜”。

---

## 1. 核心工作流

1. **全局光源设定 (`set_light`)**：定一次主光源方向（如 `top_left` / `top_right` / `back_rim` 或三维向量）、氛围预设（`neutral` / `sunset` / `moonlight` / `studio` / `dramatic`），保证全画所有分区的受光方向与冷暖色偏统一。
2. **语义分组打光 (`shade_regions` / `shade_region`)**：AI 只需告诉引擎哪些封闭分区属于哪种材质（或额外补充 1–2 条内部结构明暗交界线 `curves`），引擎自动完成梯度场求解、材质着色与 `.ora` 分层落盘。
3. **氛围发光与泛光 (`glow`)**：支持点光源、光效曲线与区域掩码的多尺度 Gaussian Bloom，输出到独立发光图层（支持 `add` / `color_dodge` / `screen` 混合模式）。

---

## 2. 5 种内置材质预设（支持参数微调）

所有材质参数均可在调用时通过 `material_overrides` / `overrides_by_material` 动态微调：

| 材质 (`material`) | 适用对象 | 光学特征 |
| :--- | :--- | :--- |
| `matte` | 布料、墙面、哑光物体 | 柔和漫反射、低高光、保留纸纹/笔触颗粒感 (`grain_mod`) |
| `skin` | 人脸、手脚皮肤 | 柔和过渡 + 明暗交界线处暖色次表面散射 (`sss_strength`, `sss_color`) |
| `hair` | 头发、毛发 | 各向异性条带状“天使环”高光 (`aniso_band`) + 边缘透光 |
| `metal` | 铠甲、刀剑、饰品 | 极窄硬边明暗交界线、高对比度锐利高光 (`specular_power=48`) + 强环境反光 |
| `translucent` | 水面、玻璃、宝石 | 强边缘菲涅耳亮边 (`fresnel_edge`) + 锐利点状高光 + 轻盈浅阴影 |

---

## 3. 画风路由与 M1 本机模型降级策略

每种画风在 `skills/brush-painter/styles/<style>/config.json` 的 `"lighting"` 字段中声明独立管线与目标图层：

- `cel_shading` (`cel_hybrid`)：硬边赛璐珞明暗交界线 + `multiply` 阴影层 + `color_dodge` 高光层 + `add` 特效层（自动联动 `apply_cel_anti_clipping` 高光断线）。
- `boneless_watercolor` (`watercolor_depth`)：软过渡 + `pigment` 减色混合阴影 + 水彩纸纹调制。
- `colored_pencil` (`pencil_tonal`)：受纸纹与排线肌理调制的明暗过渡。
- `chinese_ink` (`ink_atmosphere`)：弱化西式高光，保留大气纵深与水墨浓淡过渡。

当 `weights/` 下存在对应画风的 ONNX/CoreML 模型（如 `depth_anything_v2_vits.onnx`、`cel_shading_net.onnx`）时，引擎自动通过 M1 `CoreMLExecutionProvider` 懒加载推理；若权重尚未下载，则自动平滑降级为 **多尺度轮廓 SDF + 方向梯度线求解器**，保证全链路零报错运行。

---

## 4. CLI 与 `batch_script` 调用示例

```bash
# 1. 设定全局光源
uv run python brush_cli.py set_light -j '{"direction":"top_left","mood":"sunset","intensity":1.0}'

# 2. 按材质分组一键打光（自动落盘到 shadow / highlight 独立图层）
uv run python brush_cli.py shade_regions -j '{
  "groups": {"skin": [1, 4], "hair": [2, 3, 5], "metal": [8]},
  "overrides_by_material": {"skin": {"sss_strength": 0.40}}
}'

# 3. 为特定分区补充手绘明暗交界线（可选）
uv run python brush_cli.py shade_region -j '{
  "region_id": 1,
  "material": "skin",
  "curves": [{"type": "terminator", "points": [[0.42,0.28],[0.48,0.42],[0.45,0.56]], "softness": 0.16}]
}'

# 4. 添加点状/曲线发光与 Bloom 泛光
uv run python brush_cli.py glow -j '{"points":[{"x":0.68,"y":0.35,"radius_px":64,"intensity":0.9}],"color":[255,215,130]}'
```

在 `batch_script` 中可直接调用 `c.set_light(...)`、`c.shade_region(...)`、`c.shade_regions(...)`、`c.glow(...)`。
