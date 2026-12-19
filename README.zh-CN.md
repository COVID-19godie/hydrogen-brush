# Hydrogen — 让 AI 逐笔绘画，让画师接着创作

[画师手册](docs/ARTIST_GUIDE.md) · 选画笔、提修改意见、交付分层作品


Hydrogen 是一个可编程绘画引擎。AI 可以用画笔铺色、塑形、调整光影。画师可以在 Krita、MyPaint 或 GIMP 中打开分层的 `.ora` 工程，修改其中一层，再交给 AI 继续画。

---

## ✨ 精选画风展示（全部由 Hydrogen 驱动绘制）

| 国风墨韵 (`chinese_ink`) | 彩铅叠色 (`colored_pencil`) |
| :---: | :---: |
| ![chinese_ink](docs/showcase/chinese_ink.png) | ![colored_pencil](docs/showcase/colored_pencil.png) |
| **写意柿子 · 叶子洇墨与自然叶脉** | **草莓奶油纸杯蛋糕 · 彩铅排线与立体奶油** |

| 赛璐珞平涂 (`cel_shading`) | 没骨水彩 (`boneless_watercolor`) |
| :---: | :---: |
| ![cel_shading](docs/showcase/cel_shading.png) | ![boneless_watercolor](docs/showcase/boneless_watercolor.png) |
| **赛璐珞少女 · 像素级分区 + 高光断线/眉发防穿模** | **没骨水彩 · 湿画晕染与多层叠加** |

---

## 🧠 核心原理与技术亮点

1. **真实物理笔刷引擎 (`libmypaint` C Bridge)**
   - 通过 `engine/_mypaint_bridge.c` 封装 `libmypaint` 物理笔刷动力学，配合 `engine/mypaint_canvas.py` 支持水墨洇染 (`wash` / `ink_wash`)、彩铅排线 (`pencil`)、水彩湿叠、赛璐珞平涂与空气感阴影 (`flat_cel` / `airbrush`)，并实时记录每一笔的渲染过程生成延时摄影 (`timelapse.mp4`)。

2. **对比度像素级封闭分区 (`analyze-ref` + `c.selection("region")`)**
   - 针对纯线稿输入，先等比自适应置入透明顶层线稿（保留抗锯齿深色墨线），再通过对比度与连通域边界闭合算法自动提取最多 64 个闭合色块区域并缓存 `1px` 羽化掩码。
   - AI 只需调用 `c.selection("region", id=...)` 或 `ids=[...]`，即可像“寻迹小车”一样把颜色精准锁在对应区域内，彻底告别涂出线外的问题。

3. **赛璐珞防穿模算法 (`apply_cel_anti_clipping`)**
   - 在渲染合成阶段自动执行两项动漫专业处理：
     - **高光断线**：当 `stage="highlight"` 高光笔触经过线稿时，自动将线稿在该区域的透明度衰减至 `18%`，呈现通透的呼吸感；
     - **眉发半透**：在头发与眉毛/额头交叠区域自动将线稿透明度柔和衰减至 `42%`，实现动漫常见的“透眉”效果而不死黑穿模。

4. **AI 画完、人接着修的 `.ora` 双向接力 (`OpenRaster`)**
   - 每次绘制都会导出标准分层的 `project.ora`（包含 `background`、`base_paint`、`shadow`、`highlight`、`lineart` 等独立图层）。
   - 人类画师可用 **Krita / MyPaint / GIMP** 直接打开 `project.ora` 修改任意图层；保存后还可以通过 `--from-ora` 重新导入画室让 AI 接着继续画。

5. **2D 结构梯度光效与分材质渲染（详见 [LIGHTING.md](file:///Users/zmg/Documents/brush/docs/LIGHTING.md)）**
   - 内置 `skin` / `hair` / `matte` / `metal` / `translucent` 五种材质预设与可微调参数，支持 `color_dodge` / `add` / `soft_light` 混合模式与 Bloom 泛光，光影自动分离写入独立 `.ora` 图层。

6. **三维解剖虚拟画室（`Anatomy Studio`，详见 [ANATOMY_STUDIO.md](docs/ANATOMY_STUDIO.md)）**
   - **三层真实医学解剖体（Z-Anatomy / Open-Anatomy-3D，CC BY 4.0）**：支持 `skin`（体表石膏像）、`muscle`（41 组艺用肌肉 Écorché）、`skeleton`（28 组医学骨骼与完整头骨）与 `xray`（半透明皮肤透视头骨与骨骼）四视图渲染。
   - **无损多通道与分类 3D 姿态库**：内置 24 个分类 3D 姿态（`portrait` / `seated` / `standing` / `gesture` / `action`），经 Blender 无头渲染输出 16-bit 深度 (`depth_16bit.png`)、法线 (`normal_16bit.png`)、部位遮罩 (`object_id.png`) 与 3D 投影关键点 (`landmarks.json`)。
   - **MediaPipe 关键点检测**：支持 Face(478) / Pose(33) / Hand(21×2) 检测，并通过 `anatomy sync-guides` 一键同步为画布辅助线（不污染成图）。

---

## 🚀 快速开始

### 环境准备

```bash
# 核心依赖（绘画 / 分区 / .ora / 线稿诊断，已足够日常使用）
uv sync

# 可选能力（按需）
uv sync --extra anatomy  # Anatomy Studio：MediaPipe 关键点检测（配合本地 Blender 使用 3D 解剖画室）
uv sync --extra vision   # SAM2 / FastSAM AI 分区补全、Paint Transformer（torch、onnxruntime）
uv sync --extra gemini   # 仅 legacy/ 旧脚本需要
uv sync --extra video    # 仅 legacy/klecks 需要（Playwright）
uv sync --group dev      # pytest 测试：python -m pytest -q

# 编译 libmypaint 桥接动态库（macOS / Linux）
# 需确保系统已安装 libmypaint, json-c, glib-2.0
```

`brush_cli.py health` 会列出各可选能力是否可用（`capabilities.features`）。

### 常用 CLI 命令 (`brush_cli.py`)

```bash
# 1. 启动常驻画室 Daemon
uv run python engine/daemon.py

# 2. 创建指定画风的绘画会话（支持 chinese_ink / colored_pencil / cel_shading / boneless_watercolor）
uv run python brush_cli.py init my_session --width 1280 --height 720 --style cel_shading

# 3. 置入线稿参考（自动规范化：透明底/反相/灰底），先诊断断线，再分区分析
uv run python brush_cli.py reference my_session path/to/lineart.png --mode lineart
uv run python brush_cli.py lineart-check my_session
uv run python brush_cli.py analyze-ref my_session

# 4. 从人类画师修改后的 .ora 工程恢复会话继续绘制
uv run python brush_cli.py init resumed_session --from-ora path/to/project.ora

# 5. 导出最终成图、.ora 分层工程与延时摄影
uv run python brush_cli.py render my_session

# 6. Anatomy Studio：检索 3D 姿态、渲染三层解剖底稿并同步辅助线（详见 docs/ANATOMY_STUDIO.md）
uv run python brush_cli.py pose search "持书"
uv run python brush_cli.py pose load gentleman_seated_book --ai gemini --session my_session --apply-camera-hint
uv run python brush_cli.py anatomy render --ai gemini --session my_session --layer all
uv run python brush_cli.py anatomy sync-guides --ai gemini --session my_session --source render
```

---

## 🎛️ 闭环 Scene IR 评测与 4B / 9B 回放对比

除了传统油画工作流，Hydrogen 还包含面向多模态/文本模型的闭环 **SceneIR** 评测基准：两张真实照片，在 **≈165 KiB gzip（≈169 kB）** 载荷预算下重建，带零 AI 的 DCT 基线（`A2`），4B / 9B / 云端模型均为仅写 JSON 计划的零样本运行。

- **Hugging Face 评测集与完整受控表**：[Zhang-mg/hydrogen-brush-benchmark](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark)（原始跑分：[benchmarks/leaderboard.json](https://github.com/COVID-19godie/hydrogen-brush-public/blob/main/benchmarks/leaderboard.json)）
- **2×2 同屏对比回放（原图 | Qwen3-4B | Qwen3.5-9B | Qwythos-9B；早期 `m36` 批次）**：
  - [CityStreet 四宫格回放 (MP4)](docs/showcase/compare_4B_9B_Qwythos_CityStreet.mp4)
  - [OutdoorPortrait 四宫格回放 (MP4)](docs/showcase/compare_4B_9B_Qwythos_OutdoorPortrait.mp4)

**4B / 9B 模型如何作画（高层决策 + 引擎拟合）**：模型并不直接手写几十万字节的坐标，而是基于统一的 95 KB 初始底座（`gradient_mesh` → `gaussian_splat` → `fiber_trace` → `frequency_field`），输出简短 JSON 指定 2～3 个局部修复框 `rois`、预算分配与 DCT `quant_step`；引擎随后在模型选中的区域内执行 `auto_optimize_region`（回放视频中的黄色选区框）并用 `fit_frequency_field` 收尾高频细节。

**当前证据（协议批次 `m381b`，调优 `A2-sweep` 基线；2 张图 × 每格 1 次，零样本）**：16 个模型运行中 4 个在 MAE 上胜 A2，0 个同时在 MAE 与 SSIM 上胜 A2。同一配置在两批次间会翻转（`OutdoorPortrait` 上 4B 纯文本 `V0`：`m381` 为 `1.6633`，`m381b` 为 `1.7610`；9B 多模态 `V2`：`m381b` 为 `1.6789`，`m381` 为 `1.7825`），因此**尚不能证明零样本稳定优于纯算法编解码器**。数据支持的是：4B 纯文本模型可驱动完整 JSON→引擎闭环并落在与调优后 DCT 基线相同的 MAE 区间，且每一步确定性、可复算。

| 场景（批次 `m381b`） | A2-sweep 基线 MAE / SSIM | 最佳零样本运行 | ΔMAE vs A2 | ΔSSIM vs A2 |
|---|---:|---:|---:|---:|
| OutdoorPortrait | 1.7448 / 0.9709 | 9B 多模态 `V2` — 1.6789 / 0.9706 | −0.0659 | −0.0003 |
| CityStreet | 9.8947 / 0.7835 | MiniMax M3.1-Flash `V2` — 9.6334 / 0.7671 | −0.2613 | −0.0164 |

两批次的逐行表、run ID、局限性与去重说明见 [Hugging Face 数据卡片](https://huggingface.co/datasets/Zhang-mg/hydrogen-brush-benchmark)。

---

## 📁 目录结构

```text
hydrogen-brush/
├── brush_cli.py                # 命令行画室客户端
├── engine/
│   ├── _mypaint_bridge.c       # libmypaint C 桥接层
│   ├── mypaint_canvas.py       # 多图层物理画布、分区选区、防穿模与 .ora 读写
│   ├── daemon.py               # 常驻 HTTP 画室服务
│   ├── timelapse.py            # 逐帧延时摄影生成
│   └── ...
├── docs/showcase/              # 4 种画风代表作展示图
├── skills/brush-painter/       # Agent 绘画工作流规范 (SKILL.md)
├── assets/                     # 笔刷预设与参考资源
└── pyproject.toml              # uv 依赖配置
```
