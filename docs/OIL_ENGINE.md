# 2.5D 油画内核试用

新增的四支笔直接使用 engine/oil_engine.py 的 CPU 栅格化器。MyPaintCanvas 仍依赖现有 libmypaint 桥存取 RGBA 图层。oil_bristle 及其他原有笔刷继续走旧路径。显式指定以下四种笔名即可，不需要新建画风。建议每种材质使用独立图层。

| 名称 | 默认厚度 | 用途 |
|---|---:|---|
| oil_flat | 0.28 | 圆端铺底、塑形 |
| oil_dry | 0.14 | 较高接触阈值，露出布纹 |
| oil_impasto | 1.15 | 有刷束脊线的厚涂 |
| oil_knife | 0.85 | 方形、刚性刀面铺色，目前无法刮除旧颜料 |

## 画室脚本

```python
c.stroke("wet", "oil_flat", [
    dict(points=[[.35,.2,.9],[.35,.8,.9]], size_px=90, color=[248,196,42], wetness=1)
])
c.stroke("wet", "oil_impasto", [
    dict(points=[[.1,.5,.9],[.9,.5,.85]], size_px=64, color=[32,101,184],
         thickness=.75, paint_load=.95, bristle_count=28, pickup=.65, seed=12)
])
c.dry_oil("wet", .5)
c.oil_light(-45, .32)
```

Python 直接调用画布时使用 draw_brush_strokes(layer, stage, brush_type, strokes, capture_every=0)。默认笔径 20 px。路径 x、y 为归一化坐标，第三维为压力，默认不开收锋。单笔参数 paint_load、wetness、pickup 取 0–1，分别默认 1、0.8、0。thickness 取 0–5 相对单位，bristle_count 取 1–64。dry_oil 按比例降低指定层的湿度，无自动计时。render(relief=False) 可查看颜色层，render(light_angle=135) 只改变当前预览，持久设置使用 canvas.oil_angle 和 canvas.oil_strength。批量任务建议关闭中间帧，控制撤销历史的内存占用。

## 物理近似与工程格式

- 画布几何为可复现的亚麻纤维高度场，独立于 grain 视觉噪声。刷束沿路径切线转向并有有限滞后，压力、载量、布纹、已堆积颜料与选区共同决定接触量。沿一笔取最大接触包络，同一笔折返不会重复堆高。分两笔可累积。
- 每个油画层额外使用两个 float32 通道，约 8 字节/像素，不含快照。湿画仅从同层已有颜料估算三通道吸收与散射比，笔尖携色会沿途减弱。尚无颜料质量守恒、跨层流动、真实弹性丝束或 GPU 加速。
- 受光基于各层自身的厚度和布纹梯度，平面响应为零。明暗变化不写回颜色层。不同图层间不共享厚度。旧笔刷直接盖在油画层上不会产生对应高度，建议另建图层。
- ORA 的标准图层存未打光颜色，mergedimage.png 存当前光照预览。每个油画层使用同名 .png.oil 扩展，按 H × W × 2 存小端 float32 厚度和湿度。stack.xml 记录版本、光照、纸张及颗粒。第三方应用可能忽略或删除扩展，继续绘制请保留原始 ORA，分享外观可直接使用 PNG。

## 本次复现

在仓库根目录执行。后两条命令要求新的输出目录，最后一条依赖此前原尺寸试验的 focus.ora 和对照组 results.json。

```sh
.venv/bin/python -m examples.oil_surface_cards
.venv/bin/python -m examples.oil_from_blank reference.png sessions/new_oil
.venv/bin/python -m examples.oil_surface_trial reference.png sessions/monet_native sessions/monet_tuft_final sessions/new_surface
.venv/bin/python -m pytest -q
```

空白画布试验使用结构张量规划路径，直接从底色起笔，不运行 Paint Transformer。724 × 900 下保留 25,576 条路径。RGB MAE 为 7.656，边缘 F1 为 0.827，旧混合路径相应为 6.203、0.815。笔数、起点和规划预算不同，不能单独归因于内核。工程回读重绘与 PNG 一致。

原尺寸试验在已有混合画布上追加一层。5,849 条路径哈希与旧实验一致，新笔有 5,848 条实际接触。对比未经筛选的旧多刷毛笔，RGB MAE 从 7.524 降至 7.503，边缘 F1 从 0.7433 升至 0.7452，纹理误差从 3.1352 降至 3.1339。追加层前底画 RGB MAE 为 7.431，说明小幅边缘收益伴随颜色损失。单次计时仅供参考。

## 湿层挤压与刷束回弹

新参数均位于单条 stroke 字典内。默认 push=0、elasticity=0，沿用上一版手感。只在独立油画内核的四支笔上生效。建议把需要互相影响的颜色画在同一图层。

```python
c.stroke("paint", "oil_impasto", [
    dict(points=[[.1,.6,.86],[.46,.32,1],[.88,.58,.82]],
         size_px=58, color=[42,95,120], wetness=.9,
         push=.28, elasticity=.75, seed=8)
])
c.stroke("paint", "oil_knife", [
    dict(points=[[.24,.18,.8],[.31,.75,.95]],
         size_px=28, scrape=True, push=.65)
])
```

- push 从 0 到 1 控制已有颜料的横向位移量。压力、覆盖、选区和原有湿度共同决定实际转移比例，单笔最多移动局部体积的 85%。同一笔先移动旧颜料，再铺新颜料。已经干燥的颜料不会被推走，但仍可被新颜料覆盖。
- 画刀的 scrape=True 为无新增颜料的推刮模式，默认 push=.8。它不向画布补色，也不将材料带出画布。用 opacity 和压力控制接触，忽略 paint_load、thickness、pickup。普通落笔继续使用原有参数。撤销恢复颜色、湿度和厚度。
- elasticity 从 0 到 1 调节刷束形变。每束在笔触内部保留独立的横向位移和速度，按行程积分临界阻尼弹簧。转向造成滞后，减压改变铺展，重新走直会回稳。画刀不参与弹簧计算。不是按真实时间或三维单毛碰撞计算。
- 转移按画布像素网格进行双线性分配，累加体积、含湿量、体积加权 RGB 与光学厚度。越界或不可画的份额留在原处。RGB 与透明度最终仍受 8 位量化影响。这里的守恒只针对推刮中的厚度总和及含湿量，不包括添加新颜料、清除、拾色或直接擦除。

### 验证

```sh
.venv/bin/python -m examples.oil_dynamics_cards
.venv/bin/python -m examples.oil_from_blank reference.png sessions/new_dynamics --push .28 --elasticity .75
.venv/bin/python -m pytest -q tests/test_oil_dynamics.py
```

试笔卡 knife.png 上排为干层，下排为湿层，均沿同一路径推刮。opposite.png 使用相反光向。bend.png 上排关闭回弹，下排开启。莫奈评测沿用旧规划器与阈值，但自适应纠错会改变后续落笔，不能当作固定路径对照。
