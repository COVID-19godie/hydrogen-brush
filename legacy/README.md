# legacy/

历史探索路线，**不属于当前主线**（主线：`engine/mypaint_canvas.py` + `daemon.py`）。保留仅供参考，不保证可运行，也不被测试覆盖。

- `klecks_*`：Klecks 浏览器画板 + Playwright 逐笔绘制
- `gemini_painter`：Gemini 逐笔绘制
- `mypaint_painter`：早期 MyPaint + Gemini 临摹流程

这些模块需要可选依赖（`google-genai`、`playwright`），安装：`uv sync --extra gemini --extra video`。
对应的启动脚本在被 `.gitignore` 忽略的 `experiments/run_*_paint.py`，其 import 已改为 `legacy.*`。
