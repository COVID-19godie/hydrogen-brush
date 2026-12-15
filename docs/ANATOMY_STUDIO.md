# Hydrogen Brush — Anatomy Studio 使用手册

**Anatomy Studio** 为 AI 画师提供独立的三维虚拟画室与人体解剖结构辅助系统，解决人物肖像与动态绘画中五官透视不统一、头肩比例失调、手部接触与明暗体积混乱等结构瓶颈。

## 核心能力

1. **三层真实医学解剖体（基于 Open-Anatomy-3D / Z-Anatomy，CC BY 4.0）**
   - 首次渲染时自动按需缓存到 `weights/anatomy/open_anatomy/`（不占用 Git 仓库体积），支持男女双体型：
     - **Skin (`clay.png`)**：真实体表石膏像光影参考
     - **Muscle (`muscle.png`)**：41 组艺用解剖肌肉群（Écorché：胸锁乳突肌、三角肌、胸大肌、肱二/三头肌、股四头肌等）
     - **Skeleton (`skeleton_3d.png`)**：28 组医学骨骼（完整头骨、眼眶、颧弓、上下颌、锁骨、肋骨笼、脊柱、骨盆与四肢长骨）
     - **X-Ray (`xray.png`)**：半透明皮肤透视内部头骨与骨骼定位
2. **多通道无损数据底稿（`sessions/<ai>/<作品>/anatomy/passes/`）**
   - `depth_16bit.png`（16-bit 空间深度）、`normal_16bit.png`（16-bit 表面法线）、`silhouette.png`（前景剪影）、`object_id.png`（部位遮罩）、`skeleton.png`（骨骼投影）、`construction.png`（Loomis 头部中轴线与体块辅助线）、`landmarks.json`（画布像素坐标投影）。
3. **分类 3D 姿态库（24+ 精选原生 3D 姿势，不丢深度信息）**
   - 分类：`portrait`（肖像头肩）、`seated`（坐姿）、`standing`（站姿）、`gesture`（手部透视）、`action`（动态构图）。
   - 全程使用 3D 关节角度，支持任意相机焦距、方位角、俯仰角与主光方向切换。
4. **MediaPipe 关键点检测（478 面部 + 33 姿态 + 21×2 手部）**
   - 用于分析参考图或自检当前画布，一键同步至会话辅助线（`sync-guides`，不污染 `final.png`）。

## 环境安装

```bash
# 安装 MediaPipe 关键点检测依赖
uv sync --extra anatomy

# 本机需安装 Blender（macOS 默认路径 /Applications/Blender.app/Contents/MacOS/Blender）
.venv/bin/python brush_cli.py anatomy probe
```

## 标准工作流（写生起稿）

```bash
# 1. 按分类或中英文关键词检索 3D 姿态
.venv/bin/python brush_cli.py pose search "持书"
.venv/bin/python brush_cli.py pose search --category portrait

# 2. 设定人物规格并加载姿态（可自动套用推荐机位）
.venv/bin/python brush_cli.py anatomy init-character --ai gemini --session my_portrait --sex male --height-cm 180 --build athletic
.venv/bin/python brush_cli.py pose load gentleman_seated_book --ai gemini --session my_portrait --apply-camera-hint

# 3. 微调头颈/躯干角度与相机光源
.venv/bin/python brush_cli.py pose adjust --ai gemini --session my_portrait --head-yaw -20 --head-pitch 4
.venv/bin/python brush_cli.py anatomy camera --ai gemini --session my_portrait --focal-mm 85 --light upper_left

# 4. 渲染三层解剖与多通道底稿（--layer all|skin|muscle|skeleton|xray）
.venv/bin/python brush_cli.py anatomy render --ai gemini --session my_portrait --layer all

# 5. 将 3D 投影关键点同步为画布辅助线（可选）
.venv/bin/python brush_cli.py anatomy sync-guides --ai gemini --session my_portrait --source render
```

## 临摹与画布结构自检（MediaPipe）

```bash
.venv/bin/python brush_cli.py anatomy detect --image path/to/portrait.png --ai gemini --session my_portrait --save-to-session
.venv/bin/python brush_cli.py anatomy sync-guides --ai gemini --session my_portrait --source detect
```
