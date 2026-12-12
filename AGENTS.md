# Hydrogen Brush

油画技法按需查阅。先运行 `.venv/bin/python brush_cli.py techniques`，再在命令末尾加一个技法名查看用法。画室脚本使用 `c.technique(layer, name, strokes)`，每笔提供 points、color、size_px。一般绘制无需读取各技法源码。

- 调整一种技法时，只读 `engine/techniques/<name>.py`。
- 调整自动运笔时，只读 `engine/techniques/planners/<name>.py`。共用寻路逻辑见同目录 `trace.py`。
- 调整选择和停笔条件时，读 `engine/techniques/decision.py`。
- 分区规划见 `docs/OIL_STRUCTURE.md`，物理画布见 `docs/OIL_ENGINE.md`，技法复测见 `docs/OIL_TECHNIQUES.md`。按当前问题选读。

已有分区底画时，用 `.venv/bin/python -m examples.oil_techniques 原图 底画目录 新输出目录 [--region 区域名] [--goal balanced|contours|texture]`。只看最后一行 JSON，keep 采用 output，stop 保留原稿。多步试画见 `engine/techniques/sequences.py`。
