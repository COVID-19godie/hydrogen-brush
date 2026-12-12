# Hydrogen Brush 优化分析（光效之后的下一步）

> 仅分析，不含代码改动。范围依据用户选择：**① 出图质量 + ② 工程健壮性 + ④ Agent 工作流**；Phase 2（RTX 5060 GPU 迁移）暂缓。
> 审计时间：2026-12-11。

## 0. 现状快照

| 项 | 观察 |
|---|---|
| Git | 仅 1 个提交；`README/PROJECT_PLAN/brush_cli/daemon/mypaint_canvas/SKILL/pyproject/uv.lock` 共约 +1249/−320 行**未提交**，`docs/LIGHTING.md` 等新文件未跟踪 |
| 测试 | 仓库无 `tests/` 目录，无自动化回归 |
| 代码规模 | `mypaint_canvas.py` 2975 行 / 97 个方法（单文件承载笔刷、选区、光效、分区、渲染）；`daemon.py` 1184 行 |
| QA 数据 | 34 个 session 中仅 4 个有 `qa_history.jsonl`，共 8 条记录 → 远不足 Phase 3 Step 2 所需的 500–2000 条 |
| 忽略规则 | `.gitignore` 忽略 `sessions/ experiments/ weights/ archive/ third_party/ video_build/`（体积合理），但 `.gemini/` 也被忽略，规则文件不入库 |
| 体积 | `archive` 984M、`third_party` 220M、`weights` 253M、`sessions` 94M，另有根目录 15M 的 mp4 |

---

## 1. 出图质量（优先级 P0）

光效解决后，质量短板主要在"几何/结构"与"稳定性"，而非"光"。

1. **线稿—色块贴合是最大的上限瓶颈**
   - 当前分区依赖对比度 + 连通域，最多 64 区；线稿有缺口（漏线）时颜色会"漏"到相邻区域。
   - 方向：分区前做**断线闭合诊断**（报告缺口位置与数量）、对漏区自动报警，而不是等画完看 `outside_selection_ratio`。
   - 区域过细（发丝、睫毛）或过粗时 64 上限会误合并，需评估是否做层级分区（粗→细）。
2. **写实人像 / 手部 / 复杂材质仍靠 Agent 手写笔触**
   - 实验目录里有 `mypaint_002_realistic_portrait`、`hydrogen_portrait_v1`，说明写实路线已尝试但未进入展示（README 只展示 4 种风格化作品）。
   - 建议先明确：**写实人像是目标还是副线**（见文末问题 1），否则会在两条路线上分散精力。
3. **画风一致性**
   - 4 个画风包（水彩/国画/彩铅/赛璐珞）规则靠 `guide.md` 文字约束。缺**每画风的"金标准"样图 + 指标阈值**，难以量化判断改动是否退化。
4. **参考图对齐度**
   - `qa_metrics` 已有"参考图对齐度"，但没有与"配色保真度（色相偏移）"和"结构保真度（边缘 SSIM）"分开统计，建议拆成独立指标以便定位问题。
5. **渲染/合成性能**
   - 2K 画布依赖图层脏缓存；光效 Bloom、分区羽化掩码等新增处理会叠加耗时。建议先**建立基准耗时表**（init / 单笔 / render / export-ora），再决定是否值得做 Phase 2。

## 2. 工程健壮性（优先级 P0–P1）

### 2.1 版本管理与可复现（P0，成本最低）
- 大量改动未提交、仅一个 commit，**任何误操作都不可回退**。建议按主题拆分提交：光效（`lighting.py` / `photo_lighting.py` / `docs/LIGHTING.md`）、daemon/CLI、SKILL/文档、依赖。
- `uv.lock` 新增 138 行：`pyproject.toml` 把 `torch`、`torchvision`、`onnxruntime`、`sam2`、`playwright`、`google-genai` 全放进核心依赖。Daemon 核心（libmypaint + numpy + opencv）并不需要它们 → 建议拆 **optional-dependencies**（`vision` / `gemini` / `video`），降低安装体积与冲突风险。
- `.gemini/rules/brush_context.md` 内容仍是早期"quickdraw_bezier / Paint Transformer 训练实验"，与当前项目（物理笔刷引擎）**严重过时**，且被 `.gitignore` 忽略。每次新对话都会载入，会误导 Agent。需要更新或归档。
- `PROJECT_PLAN.md` 与 README 未体现"光效已完成"，需同步里程碑。

### 2.2 测试（P0）
- 零测试意味着每次改光效/分区/防穿模都靠肉眼。建议最小回归集：
  1. **冒烟**：`health` → `init` → 一笔 → `render` → `export-ora`，断言图层名与尺寸。
  2. **确定性快照**：固定随机种子，对 4 个画风各跑一小段 batch_script，与金标准图做 SSIM / 均值色差阈值比较。
  3. **算法单测**：`apply_cel_anti_clipping`（18% / 42% 衰减值）、`selection` set/invert/clear、`.ora` 往返（导出→`--from-ora`→图层数一致）。
  4. **质检指标**：`compute_canvas_qa` 对已知坏图（全灰、溢出）返回预期 warnings。

### 2.3 模块结构与死代码（P1）
- 以下模块**主流程未引用**，只被 `experiments/run_*.py` 或自身互相引用：`klecks_bridge`、`klecks_painter`、`gemini_painter`、`mypaint_painter`、`canvas_board`（仅被 timelapse / 老引擎用）。`paint_transformer` 仅经 `hybrid_painter` 被 daemon 的 5 个端点（FastSAM 分割、分层油画底、PT 分区绘制、起稿、水彩晕染）使用。
- 建议：明确分三类——**核心**（mypaint_canvas, daemon, lighting, qa_metrics, style_loader…）、**可选管线**（hybrid / paint_transformer / SAM）、**历史实验**（klecks / gemini / mypaint_painter）→ 后者移入 `legacy/` 或 `experiments/`，`engine/__init__.py` 不再导出。
- `mypaint_canvas.py` 拆分建议（按职责，不改行为）：`brush/`（笔触与动力学）、`selection.py`、`regions.py`、`compose.py`（图层合成/ora）、`effects.py`（impasto / bleed / grain）。需在有测试后再动。
- `engine/daemon.py` 在端点函数内部 `from engine.hybrid_painter import ...` 延迟导入：好处是启动轻，坏处是**依赖缺失到调用时才暴露**。建议 `health` 报告各可选能力的可用性。
- 全库有 19 处 `except Exception`，需审计是否吞掉了真实错误（尤其是 daemon 渲染与 ora 导出路径）。

### 2.4 仓库卫生（P2）
- 根目录 `hydrogen_brush_bilibili_showcase.mp4`（15M）与 `video_build/`（52M，含 Chrome 用户数据 `pw_profile/`）——后者已被忽略，但前者未忽略；建议移到 `docs/showcase/` 或 Release 附件。
- `archive/` 984M 建议确认是否可迁出到 NAS。
- `docs/TECHNICAL_ANALYSIS_GOOGLE_AI_FORUM.md` 为对外发帖素材，建议与内部 `docs/` 分目录。

## 3. Agent 工作流（优先级 P1）

1. **质检数据严重不足**：Phase 3 Step 1 的代码（`inspect` / `region` / `qa-log` / `qa_history.jsonl`）已落地，但实际只有 8 条记录。需要先**强制每次作画走审稿闭环**才有数据：建议在 SKILL 里把 `inspect → region → qa-log` 设为 checkpoint 必经步骤，并在 daemon 端对"未 inspect 就 export"给出警告。
2. **SKILL 精简度**：`SKILL.md` 现为 49 行（已精简，方向正确）。风险转移到 4 个画风 `guide.md` 与国画 4 个子技法文件，建议统计各文件 token 数，并给出 Agent "最小必读集"。
3. **失败可观测**：`trace.json` / `timelapse` 已有，但缺**错误分类统计**（越界、笔刷被软拦截回退、选区为空等）。把这些写入 `qa_history` 可直接作为后续 Reward 项。
4. **Phase 3 Step 2/3 可行性**：在拿到 500+ 条样本之前，不建议启动 QLoRA；先把"硬指标 → reward"的映射写成文档（哪些指标可作为确定性 reward，哪些必须 VLM）。
5. **跨对话记忆一致性**：`PROJECT_PLAN.md`、`.gemini/rules/*.md`、`README.md` 三处记录状态，目前已出现不一致。建议只保留一处"唯一事实来源"，其余引用。

---

## 4. 推荐执行顺序

| 序 | 事项 | 价值 | 成本 |
|---|---|---|---|
| 1 | 分主题提交未入库改动；修正过时的 `.gemini/rules/brush_context.md` 与 PROJECT_PLAN | 防丢失、防误导 | 低 |
| 2 | 建立最小测试集（冒烟 + ora 往返 + 防穿模 + 选区） | 为后续一切重构兜底 | 中 |
| 3 | 线稿断线诊断 + 分区质量报告 | 直接提升出图上限 | 中 |
| 4 | 依赖拆分、遗留模块归档、`health` 报告可选能力 | 降低安装/维护成本 | 低–中 |
| 5 | 强制审稿闭环并积累 QA 数据；指标拆分（色相/结构/溢出） | 为 Step 2/3 备料 | 中 |
| 6 | 拆分 `mypaint_canvas.py`（在测试保护下） | 长期可维护 | 高 |
| — | Phase 2 GPU（暂缓），先做基准耗时表再评估 | — | — |

## 5. 决策记录（前四问已定）

| # | 问题 | 决策 | 理由 / 影响 |
|---|---|---|---|
| 1 | 写实 vs 风格化 | **以 4 个风格化画风为主，写实人像降为实验线**（用户已确认） | 写实对笔触/结构要求过高；`hydrogen_portrait_v1`、`mypaint_002_realistic_portrait` 归入 `experiments/`，不再占用质量指标与 README 篇幅 |
| 2 | 线稿来源 | **两种都支持，但以“用户自带/外部生成线稿”为准设计**，不依赖生成阶段保证闭合 | 引擎无法控制外部线稿质量，因此“断线闭合诊断 + 分区质量报告”是必做项（P0）；AI 生成线稿时额外加线宽/闭合约束作为锦上添花 |
| 3 | 对外目标 | **近期按“可公开展示”准备**（仓库已有 B 站视频与论坛发帖素材） | 优先：README/PROJECT_PLAN 同步、依赖拆分（`vision`/`gemini`/`video` 可选）、一条命令安装与 `health` 自检；暂不做完整开源运营 |
| 4 | legacy 模块 | **同意归档**：`klecks_*`、`gemini_painter`、`mypaint_painter` 移至 `legacy/`，`engine/__init__.py` 不再导出；`hybrid_painter`/`paint_transformer` 保留为“可选管线” | 先补测试再移动，移动后跑冒烟测试确认 daemon 正常 |

### 据此调整后的优先级

1. 提交未入库改动 + 修正过时的 `.gemini/rules` / `PROJECT_PLAN`（立即）
2. 最小测试集：冒烟、`.ora` 往返、防穿模、选区，4 画风各 1 张金标准图（P0）
3. 线稿断线诊断 + 分区质量报告（P0，对应决策 2）
4. 依赖拆分 + `health` 报告可选能力 + legacy 归档（P1，对应决策 3、4）
5. 强制审稿闭环、积累 QA 样本、指标拆分（P1）
6. 拆分 `mypaint_canvas.py`（P2，需测试保护）

### 仍待确认（可后答）

- **QA 样本目标**：想多久攒到 500 条？若要快，需要一个批量自动作画脚本。
- 是否现在开始执行第 1 步（提交与规则修正）？

## 6. 第 3 步实施记录（线稿断线诊断）

- 新增 `engine/lineart_diagnostics.py`：线稿规范化（透明底 / 反相 / 灰底自动处理）、断线检测（骨架端点配对，补上后区域数增加即判 *critical* 漏区）、闭合度评分、叠加图与补线副本（只输出新文件，不改原图）。
- 新增 `engine/lineart_source.py`：线稿统一入口，`external`（扩散模型/用户图，默认）、`agent_vector`（大模型矢量笔画，预留接口，全部声明闭合则免检）、`ora_layer`。
- `load_reference --mode lineart` 现在自动规范化（扩散模型的非白底输出不再被当成黑块）；新增 `brush_cli.py lineart-check`（输出 `lineart_gaps.png` / `lineart_closed.png` / `lineart_report.json`）。
- 真实线稿实测（768×1376）约 0.1–0.6 秒；检出点多落在眼睛、嘴角等细节，符合人工观察。
- 评分为经验值（critical −8 / 普通 −2），后续用更多真实线稿校准。

## 7. 第 5 步实施记录（审稿闭环与分维度质检）

- `engine/qa_metrics.py`：
  - 新增 `hue_similarity`（色相直方图交集）与 `palette_hue_adherence`（画风色板贴合度）；参考图色相偏移过大时触发 `hue_drift_from_ref` 警告。
  - 新增 `group_qa` 与 `qa_groups` 返回字段，将平铺指标拆分为 `tone`（明暗）、`color`（色彩/色相）、`structure`（结构/边缘对齐）、`containment`（选区外溢）四组，各自独立给出 `status` 与 `warnings`（保留原平铺字段以兼容）。
- `engine/daemon.py`：
  - `SessionState` 新增 `qa_log_count` 统计；`finish` 时计算最终 `qa_metrics` 并向 `qa_history.jsonl` 写入 `event="finish"` 基线记录。
  - 若结束前未调用 `inspect` 或 `qa-log`，`finish` 返回 `qa_warnings`（`skipped_inspect` / `skipped_qa_log`），非阻塞但明确暴露跳过的审稿步骤。
- `skills/brush-painter/SKILL.md`：将 `lineart-check` 与 `inspect → region → qa-log` 写为必经审稿门禁。
- 测试：`tests/test_qa_metrics.py` 覆盖 `qa_groups` 路由、色相漂移、溢出归类与 `finish` 审稿警告闭环，全套 34 个测试通过。

## 8. 第 6 步实施记录（`mypaint_canvas.py` 拆分）与后续选区/抠图方向

- 将原 2998 行 `engine/mypaint_canvas.py` 按职责拆分为 5 个文件（对外 API 与重导出保持 100% 兼容，34 个测试全部通过）：
  - `engine/canvas_geometry.py`（361 行）：笔刷预设/角色分级、颜料预设、样式表、样条/贝塞尔插值、`LayerMeta`、Kubelka-Munk 混色、图层混合与纸张肌理。
  - `engine/canvas_effects.py`（568 行，`EffectsMixin`）：`fill_shape`、光影体积/着色、`apply_glow`、`apply_impasto`、`apply_watercolor_bleed`、`ink_wash`。
  - `engine/canvas_ref.py`（623 行，`ReferenceMixin`）：参考图加载、线稿诊断、照片光影分析、像素级分区分析、颜料配方拟合与调色盘。
  - `engine/canvas_io.py`（321 行，`CanvasIOMixin`）：`render` / `render_region` / `render_compare_ref`、赛璐珞防穿模、`capture_frame`、`.ora` 导出与恢复。
  - `engine/mypaint_canvas.py`（1207 行）：C 桥接、图层/笔刷管理、`draw_*` 绘制原语、选区操作与 `run_paint_script` 沙盒。
- **后续发丝/衣褶细节优化方向（用户确认）**：不同类型图像（纯线稿、带底色插画、写实前景）适用不同分割/抠图方法，不硬编码单一流水线；后续应将 Trapped-Ball 平涂分区、ROI 局部放大 SAM2 点选、高精度前景 Matting（如 BiRefNet / RMBG-2.0）封装为可选工具，由大模型 Agent 根据图片类型自主选择。

## 9. 多方法按图自选分区与抠图工具箱实施记录

- `engine/region_segmenter.py`：
  - `trapped_ball_regions`：多尺度 Trapped-Ball 平涂分区（距离场 + 分水岭防漏 + 细缝残差补全），不再用 `3×3` 闭运算糊死 1–2px 发丝和衣褶缝隙。
  - `color_regions`：Lab 空间 SLIC 超像素 + `deltaE` 合并，面向带底色插画与照片。
  - `predict_roi_sam_mask`：局部 ROI 裁剪放大至 ≥512px 再跑 SAM 2.1 点选，解决全图采样漏掉细发丝/睫毛的问题。
  - `predict_fg_matte`：集成 `ZhengPeng7/BiRefNet_lite`（已预缓存至本机 `~/.cache/huggingface/hub`）输出软发丝 Alpha 遮罩，离线时自动回退 `SAM2 + GuidedFilter`。
- `engine/canvas_ref.py` / `engine/mypaint_canvas.py` / `engine/daemon.py` / `brush_cli.py`：
  - `analyze-ref` 新增 `--method auto|trapped_ball|color_regions|sam2|legacy_cv` 与 `--max-regions`（默认提升至 240）；`auto` 对线稿自动走 `trapped_ball`，对彩色图走 `color_regions`。
  - `c.selection(...)` 新增 `roi_sam`、`color_seed`、`fg_matte` 三种模式。
- `pyproject.toml`：`vision` 可选依赖新增 `transformers` 与 `kornia`；`engine/capabilities.py` 新增 `fg_matte_birefnet` 与 `trapped_ball_and_color_regions` 探测。
- `skills/brush-painter/SKILL.md`：写入按图类型自选分区/抠图方法的决策表。
- 测试：`tests/test_segmentation_methods.py` 新增 5 项测试，全套 39 个测试（含 `BiRefNet_lite` 与 `SAM 2.1` 实测）全部通过。
