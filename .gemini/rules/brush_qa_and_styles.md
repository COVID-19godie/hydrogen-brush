# Hydrogen Brush 画风分文件规则与质检闭环记忆

> 本文件位于 `.gemini/rules/`，每次新对话自动加载。

## 1. 画风配置与规则渐进式加载（增强小模型注意力）
- 4 套画风已拆分为独立画风包（代码配置 + 极简文档双拆分），禁止在 `SKILL.md` 中堆砌多画风长文或全量 19 支笔刷，也禁止在单次绘画中同时加载无关画风规则：
  - `boneless_watercolor` → `skills/brush-painter/styles/boneless_watercolor/{config.json, guide.md}`
  - `chinese_ink` → `skills/brush-painter/styles/chinese_ink/{config.json, guide.md}`
  - `colored_pencil` → `skills/brush-painter/styles/colored_pencil/{config.json, guide.md}`
  - `cel_shading` → `skills/brush-painter/styles/cel_shading/{config.json, guide.md}`
- **单一数据源（`engine/style_loader.py`）**：`init --style <name>` 自动从对应 `config.json` 加载纸张（`bg_color`/`paper_style`/`grain`）、允许笔刷白名单（`allowed_brushes` + 软拦截兜底）、色板与 `qa_profile`，并返回 `style_rule_file` 路径；**只读取当前会话对应的那 1 份 `guide.md`** 再开始作画。
- **大套小结构（`chinese_ink`）**：`styles/chinese_ink/guide.md` 为国画总纲（共同纸张/墨色/防圆点笔触硬约束），旗下按题材拆出 4 个子技法文件（`styles/chinese_ink/{xieyi_figure,gongbi_baimiao,shanshui_cunfa,huaniao_mogu}.md`），画国画时只读取总纲 + 对应的 1 份子技法文件。
- **防“点着画”引擎约束**：国画大面积渲染必须用 `c.ink_wash`（连续渐变+宣纸纤维+湿边渗化），`config.json` 中通过 `engine_tuning` 自动拉高 `dabs_per_basic_radius >= 5.5` 并软化 `hardness <= 0.32`。
- 后续若新增画风，只需新建 `skills/brush-painter/styles/<style>/{config.json, guide.md}`，`brush_cli.py`、`daemon.py` 与 `qa_metrics.py` 会自动发现并生效，无需修改引擎代码。

## 2. 本地 CV 硬质检与审稿轨迹闭环（Phase 3 · Step 1）
- `inspect` 与 `region` 会自动在干净画布上计算分画风 `qa_metrics`（`style_profile`、明暗动态范围、饱和度、边缘能量、参考图对齐度、选区外溢率 `outside_selection_ratio`、`qa_score`、`warnings`），并自动追加到 `sessions/<id>/qa_history.jsonl`。
- 局部放大审稿优先使用 `brush_cli.py region --region-id <id> --grid`；审稿后通过 `brush_cli.py qa-log --verdict ... --issue ... --repair ... --score ...` 记录纠错闭环数据，为后续 Step 2（RTX 5060 QLoRA 小 VLM）与 Step 3（GRPO）积累训练样本。
