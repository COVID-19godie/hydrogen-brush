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

## 4. Phase 2：Windows RTX 5060 GPU 加速（后续对话接续）

- 目标节点：`win`（RTX 5060，LAN `192.168.9.126` / `.131`，Tailscale `100.83.114.85`，支持 WoL）。
- 计划内容：
  1. 在 `win` 部署轻量 PyTorch CUDA 物理渲染服务（4K 厚涂法线光影、真实浅水方程水彩扩散、超分与后处理）。
  2. `daemon.py` 增加 `BRUSH_GPU_URL` 配置与健康探测：GPU 在线时自动卸载重计算，离线/休眠时无缝回退本机 CPU 实现。
  3. 结合 `brush_swatches.png` 与实测反馈继续打磨写实人像/风景的笔触质感与工作流模板。

## 5. 快速自检命令（零 API 费用）

```bash
/Users/zmg/Documents/brush/brush_cli.py health
/Users/zmg/Documents/brush/brush_cli.py init --id quick_test --width 1024 --height 1024
```
