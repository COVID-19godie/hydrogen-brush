# 莫奈临摹实验 02

运行环境为项目现有 macOS 虚拟环境、libmypaint、FastSAM、Paint Transformer 和 third_party 下的原生资源。原图为 1448 × 1800，SHA256 为 a625832c81220902094bf65b62d6595d11cb4bced39d5453fc730307eac06382。权重、参考图和输出未提交。以下命令在仓库根目录执行。基准测试要求新输出目录，精修脚本会覆盖该目录内对应的精修输出。

```sh
.venv/bin/python -m examples.oil_benchmark reference.png sessions/new900 --adaptive
.venv/bin/python -m examples.oil_finish reference.png sessions/new900
.venv/bin/python -m examples.oil_benchmark reference.png sessions/new1800 --size 1800 --adaptive
.venv/bin/python -m examples.oil_finish reference.png sessions/new1800
.venv/bin/python -m examples.oil_focus reference.png sessions/new1800 --region 780 252 972 434 --region 338 950 460 1074 --region 724 512 806 646
.venv/bin/python -m pytest -q
```

去掉 --adaptive 可运行旧策略。加 --review 可在交互终端逐阶段审稿，输入 next 继续。本轮使用自动阈值，完成后目视检查。若 report.json 中阶段不足六个，先检查最后一阶段的状态。图层 D 保留分层铺底与多尺度结果，finish 追加边缘层，focus 再叠加人工指定的局部区域。坐标按实际画布像素给出，用于选定笔触中心，边缘允许少量越界。所有可见颜色由笔刷绘制。参考图中的水印及签名也被当作图像内容近似临摹，不能视为作者署名。

## 同尺寸对照

| 路线 | 保留路径数 | RGB MAE | ΔE76 | 明度 MAE | 边缘 F1 |
|---|---:|---:|---:|---:|---:|
| 上轮 D |115209|6.735|4.631|2.382|0.722|
| 自适应 D |61282|6.329|4.384|2.257|0.513|
| 自适应 + 双侧细笔 |72745|6.203|4.277|2.205|0.815|
| 原尺寸精修后缩小 |122333|5.317|3.733|1.840|0.910|

评价统一在 724 × 900 进行，原尺寸路线多用了四倍画布像素且手工选定三个精修框。前三行可用于判断笔触预算与细节取舍。原尺寸成图直接与原图比较的指标分别为 7.431、4.540、2.720、0.741。F1 使用 Canny 60/160 与半径 2 像素的方形容差，对预处理及边缘密度敏感。均为单图、单次实验。数量统计为所选路线保留路径，不包含独立 B 组、撤销批次或笔刷内部印点。

## 结论与局限

新策略沿结构张量切线为两种长度各采样 21 个点，按预估色差收益与空间覆盖挑选路径，再根据真实渲染的整批误差决定保留。低对比细节容易被平均掉。第二步独立绘制边缘两侧的细笔触，要求 RGB MAE 与 F1 一起改善。它是现有笔刷的路径组合，未模拟颜料高度、独立刷毛变形或湿颜料交换。

原尺寸人物、男孩、手部局部 RGB MAE 依次从 6.83、8.61、7.62 降至 5.71、7.50、6.38。面部、平坦天空与衣服暗部仍缺少原作的细碎纹理。后续应在未参与调参的作品上复核，特别关注平坦区域的方向性纹理。项目已有 ORA 的 grain 回读问题仍存在，复测时显式设为零。
