# Brush v2 — 物理画板与大模型绘画引擎开发计划

> 本文件作为跨对话的持久化项目记忆，记录已完成能力、当前架构、Phase 1（本机全功能跑通）与 Phase 2（Windows RTX 5060 GPU 物理管线）的路线图。

## 1. 整体架构（本机 + RTX 5060 混合）

```
WorkBuddy / MiniMax M4 / Antigravity
          │  (Bash + 读图)
          ▼
     brush_cli.py  ──HTTP──►  engine/daemon.py (FastAPI 常驻多会话)
                                    │
                                    ▼
                        engine/mypaint_canvas.py (MyPaintCanvas)
                         ├─ C 物理笔刷: _mypaint_bridge.so + libmypaint + mypaint-brushes (19预设)
                         ├─ 运笔动力学: Catmull-Rom样条 + 钟形速度 + 压感呼吸/飞白 + xtilt/ytilt + sketch叠笔
                         ├─ 表达原语: fill_shape / selection / light_volume / palette / hatch / strands / dabs / smudge
                         └─ 光学与物理效果:
                             ├─ Phase 1 (当前): 本机 NumPy/OpenCV 实现 (图层脏缓存, pigment混色, impasto凹凸光影, watercolor_bleed, 画布肌理)
                             └─ Phase 2 (后续): 调度到 Windows RTX 5060 (PyTorch CUDA 流体水彩/4K渲染/后处理)，离线自动回退本机
```

## 2. 已完成里程碑

- [x] **底层 `libmypaint` 物理画板引擎**：[_mypaint_bridge.c](file:///Users/zmg/Documents/brush/engine/_mypaint_bridge.c) 编译 `_mypaint_bridge.so`（支持 6 维输入 `x, y, pressure, dt, xtilt, ytilt`）。
- [x] **自然运笔与笔触原语**：[mypaint_canvas.py](file:///Users/zmg/Documents/brush/engine/mypaint_canvas.py) 实现向心 Catmull-Rom 样条、起收笔压感衰减（`0.03`）、中段呼吸、`sketch` 轻扫叠笔、`hatch`、`strands`、`dabs`、`smudge`、亚麻画布肌理 `grain`。
- [x] **笔刷分级与图鉴**：19 种预设实测图鉴 [brush_swatches.png](file:///Users/zmg/Documents/brush/assets/brush_swatches.png)，`BRUSH_ROLES`（`broad` / `medium` / `fine`）尺寸安全钳与避坑回退。
- [x] **Daemon + CLI + Skill**：[daemon.py](file:///Users/zmg/Documents/brush/engine/daemon.py)、[brush_cli.py](file:///Users/zmg/Documents/brush/brush_cli.py)、[SKILL.md](file:///Users/zmg/Documents/brush/skills/brush-painter/SKILL.md)，支持 `inspect --grayscale`、`--grid` 标尺、`checkpoint` 阶段断点、`brush_studio` 独立隔离画室、`reference` 淡素描底稿、`batch_script` 安全沙盒批处理与 `OIL_PIGMENTS` 颜料调色。

## 3. Phase 1：本机核心原语与物理渲染（当前执行）

1. **图层脏缓存（Dirty Layer Caching）**
   - 每个 `LayerMeta` 维护 `dirty: bool` 与 `cached_rgba: np.ndarray | None`，仅在图层被绘制/修改时重读 C 层，未改动图层直接复用缓存，支撑 2K 画布流畅渲染。
2. **任意多边形/样条柔边填充（`fill_shape`）**
   - 支持闭合 Catmull-Rom 曲线或硬多边形、`ellipse`，支持纯色/线性渐变/径向渐变 + `feather_px` 羽化。
3. **局部选区 / 蒙版（`selection`）**
   - 画布级 `selection_mask`（支持 `set` / `invert` / `clear`），激活后所有绘制操作自动按选区 Mask 裁剪，防止画越界。
4. **光影体积叠加（`light_volume`）**
   - 基于目标图层 Alpha 距离场与指定主光方向/中心，自动生成 3D 体积明暗与边缘轮廓光。
5. **调色盘色彩和谐约束（`palette`）**
   - 支持按主色与和谐规则（`warm_cool` / `analogous` / `complementary` / `split_comp`）生成协调色板，并可选 `harmony_lock`。
6. **Kubelka-Munk 真实颜料混色（`mix_mode="pigment"`）**
   - 基于光谱吸收/散射近似实现真实颜料减色混合（蓝+黄出绿、肤色暗部通透不发灰）。
7. **厚涂立体凹凸光照（`impasto`）与水彩湿边积色（`watercolor_bleed`）**
   - 本机 OpenCV/NumPy 先跑通（Sobel 法线+Phong 凹凸高光；Curtis 边缘色素沉淀+湿边扩散），为 Phase 2 迁移至 RTX 5060 PyTorch CUDA 预留统一接口。

## 3.5 当前状态与近期路线（2026-12）

- 已完成：2D 光效（`docs/LIGHTING.md`）、本地 CV 质检（`qa_metrics.py`）、画风包（`skills/brush-painter/styles/`）。
- 方向决策：以 4 个风格化画风为主，写实人像降为实验线；线稿以外部线稿为准，需断线诊断。
- 近期顺序：提交整理 → 最小测试集 → 断线诊断/分区质量报告 → 依赖拆分与 legacy 归档 → 审稿闭环积累 QA → 拆分 `mypaint_canvas.py`。详见 `docs/OPTIMIZATION_ANALYSIS.md`。
- 不做批量自动作画脚本（成本）；Phase 2 暂缓。
- 已完成：最小测试集（`tests/`）、线稿断线诊断与统一来源接口（`engine/lineart_*`）、依赖拆分（核心 / `vision` / `gemini` / `video` extras）、`health` 能力探测（`engine/capabilities.py`）、legacy 归档（`legacy/`：klecks、gemini_painter、mypaint_painter）、审稿闭环强制门禁与分维度质检（`qa_groups`: `tone`/`color`/`structure`/`containment`，`finish` 基线记录与未审稿警告）、`mypaint_canvas.py` 模块化拆分（`canvas_geometry` / `canvas_effects` / `canvas_ref` / `canvas_io`）、多方法按图自选分区与抠图工具箱（`trapped_ball` / `color_regions` / `roi_sam` / `color_seed` / `fg_matte` + `BiRefNet_lite`）。

## 4. Phase 2（暂缓）：Windows RTX 5060 GPU 加速（后续对话接续）

- 目标节点：`win`（RTX 5060，LAN `192.168.9.126` / `.131`，Tailscale `100.83.114.85`，支持 WoL）。
- 计划内容：
  1. 在 `win` 部署轻量 PyTorch CUDA 物理渲染服务（4K 厚涂法线光影、真实浅水方程水彩扩散、超分与后处理）。
  2. `daemon.py` 增加 `BRUSH_GPU_URL` 配置与健康探测：GPU 在线时自动卸载重计算，离线/休眠时无缝回退本机 CPU 实现。
  3. 结合 `brush_swatches.png` 与实测反馈继续打磨写实人像/风景的笔触质感与工作流模板。

## 5. Phase 3：视觉质检闭环与 Agent 进化路线（借鉴 Nemotron Harness + GRPO）

> 借鉴 `Nemotron-Labs-Image-30B-A3B` 的 **Pixel as Code + Harness 审稿修复闭环 + GRPO** 思路，结合本机/Mac mini/RTX 5060 算力约束，分三步推进：

- **Step 1（当前执行 · 零训练改造 Agent Harness）**：
  1. **本地 CV 硬质检（零 API 成本）**：在 `inspect` 中自动计算量化指标（明暗动态范围/直方图分布、饱和度/防发灰检测、选区外溢率、线稿保留度），先把硬伤拦截在本地。
  2. **局部放大审稿与 Repair Loop**：支持 `inspect --crop x,y,w,h` / `--region <id>` 局部高清裁剪审稿，支撑“发现问题 → 局部重绘 → 复检”闭环。
  3. **审稿纠错轨迹落盘**：自动在 `sessions/<id>/qa_history.jsonl` 记录每次 `inspect` 指标、审稿结论与修复动作，沉淀高质量训练样本。
- **Step 2（后续 · 本地小 VLM 接管日常质检）**：
  - 攒够 500–2,000 条 `qa_history.jsonl` + `trace.json` 样本后，在 RTX 5060（QLoRA）微调 3B–4B 轻量 VLM（如 Qwen3-VL-4B），部署到 Mac mini / 5060 担任零成本日常质检员，云端大模型只负责全局构图与疑难精修。
- **Step 3（远期 · 确定性 Reward + GRPO 自我博弈）**：
  - 将 Step 1 的代码化 CV 指标、选区贴合度、`palette` 和谐度与防穿模规则作为 Reward Function，对轻量绘画 Agent 做 GRPO 强化学习，实现运笔参数与修图策略的自我进化。

## 6. 快速自检命令（零 API 费用）

```bash
/Users/zmg/Documents/brush/brush_cli.py health
/Users/zmg/Documents/brush/brush_cli.py init --id quick_test --width 1024 --height 1024
```
