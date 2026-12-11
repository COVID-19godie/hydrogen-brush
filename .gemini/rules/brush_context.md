# Hydrogen Brush 项目上下文

> 每次新对话自动加载。状态以 `PROJECT_PLAN.md` 为唯一事实来源，本文件只放稳定约定。

## 1. 项目定位
- 物理笔刷 AI 绘画引擎：`libmypaint` C 桥 + `engine/mypaint_canvas.py` + FastAPI `engine/daemon.py` + `brush_cli.py`，Agent 技能见 `skills/brush-painter/SKILL.md`。
- **主打 4 个风格化画风**：`chinese_ink` / `colored_pencil` / `cel_shading` / `boneless_watercolor`。写实人像为实验线，不作为质量目标。
- 已完成：物理笔刷、像素级分区上色（`analyze-ref` + `selection("region")`）、赛璐珞防穿模、`.ora` 双向接力、2D 光效（见 `docs/LIGHTING.md`）、本地 CV 质检与 `qa_history.jsonl`。

## 2. 已归档（勿再当作主线）
- `quickdraw_bezier` / Learning-to-Paint 训练实验（exp_001~005）、Klecks / Gemini 逐笔 / Paint Transformer 路线均为历史探索，仅在 `experiments/` 与 `legacy/` 中保留（`legacy/` 不被测试覆盖、不在主线 import 链中）。

## 3. 当前路线（详见 `docs/OPTIMIZATION_ANALYSIS.md`）
1. 提交整理 → 2. 最小测试集 → 3. 线稿断线诊断与分区质量报告 → 4. 依赖拆分与 legacy 归档 → 5. 强制审稿闭环积累 QA 样本 → 6. 拆分 `mypaint_canvas.py`。
- Phase 2（RTX 5060 GPU 迁移）暂缓。**不做批量自动作画脚本**（API 成本考虑），QA 样本靠日常作画自然积累。

## 4. 约定
- 使用 `.venv/bin/python` 运行；快速自检：`./brush_cli.py health`。
- 下载 HuggingFace 模型/权重时，**一律优先设置 `HF_ENDPOINT=https://hf-mirror.com`** 镜像站（若镜像重定向或走 XET 卡顿，加 `HF_HUB_DISABLE_XET=1` 并走本机代理 `http_proxy/https_proxy=http://127.0.0.1:7897`）。
- 大体积目录（`sessions/ weights/ archive/ third_party/ video_build/ experiments/`）不入 Git。
