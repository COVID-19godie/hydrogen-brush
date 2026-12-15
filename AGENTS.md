# Hydrogen Brush

**核心目标**：绘画质量与作品完成度优先。画师（大模型）自主决定选材、技法、审稿时机、局部放大尺度与收尾，不被固定阈值或机械流程限制。引擎功能已冻结，仅作数据分析、无损看图与画布原语支持。

## 核心规则

- **不设严格分工与禁止跨模型代画**：不设严格模型分工，用户在哪个模型的对话框派发绘画或开发任务，就由该模型在当前主窗口直接完成；严禁任何模型（包括 ChatGPT/Codex、Gemini 等）通过脚本或 CLI 调用 MiniMax 等其他模型代画，也不得开启子会话或用子代理代画。
- **通道与目录**：通过 `brush_cli.py`（`127.0.0.1:18923`）作画；`init` 必须显式传入 `--ai <name>`，所有产物写入 `sessions/<ai>/<作品>/`。
- **发布隔离**：只读发布版仅作调用，不修改发布版源码或历史作品。
- **无损视觉**：`checkpoint.png` 与 `region --out-dim 0` 均默认原尺寸无损 PNG，不降采样压缩。
- **连续笔触**：大形与轮廓使用 `stroke` / `wash` 连续路径，`dabs` 仅用于局部点状肌理。
- **按需扩展**：`analyze-ref`、`plan-strokes`、`trial-region`、`qa-log` 以及三维解剖画室 `anatomy` / `pose` 均为可选工具，不强制使用。油画技法参数见 [docs/OIL_TECHNIQUES.md](docs/OIL_TECHNIQUES.md)，三维解剖与姿态库用法见 [docs/ANATOMY_STUDIO.md](docs/ANATOMY_STUDIO.md)。
- **Git 与任务交接**：改动在独立分支 `git commit` 后交接；任务管理见 [docs/TASK_MANAGEMENT.md](docs/TASK_MANAGEMENT.md)，工作流见 [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md)。工具调用由 `engine/agent_log.py` 自动记录到 `logs/<ai>/`。
