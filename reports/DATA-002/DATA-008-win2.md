# DATA-008 · win2 独立校验 win1 合成样本报告

- **节点**：`win2`（`DESKTOP-P6QCQPO` / `<LAN_IP>`，AMD Ryzen 9 6900HX + 32GB RAM）
- **仓库与环境**：
  - 仓库路径：`C:\Users\zmg\AppData\Local\HydrogenBrush\repo`（分支 `codex/DATA-002-synth`，提交 `845278d`）
  - Python 环境：`C:\Users\zmg\AppData\Local\HydrogenBrush\repo\.venv\Scripts\python.exe`（Python `3.12.8`，`numpy==2.5.5`、`pillow==13.0.0`、`opencv-python-headless==5.1.0.95`）
  - Git：`C:\Program Files\Git\cmd\git.exe`（`git version 2.56.1.windows.2`）
- **被测样本包**：从 `win1`（`C:\Users\zmg\AppData\Local\HydrogenBrush\synthetic\win1`）打包（`576,808` 字节）传输至 `win2` 临时目录 `C:\temp\win1` 解压校验（`2,001` 个文件，`1,213,502` 字节；校验后已清理临时文件）
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -m training.synthetic.validate C:\temp\win1
  ```
- **固定种子与样本区间**：`seed=260612`，`s0000260612` ~ `s0000261611`（`1,000` 条，`64×64` RGB）
- **校验结果**：`{"samples": 1000, "errors": []}`（清单、SHA-256、尺寸、RGB 模式、唯一编号与单笔动作全部通过，无错误）
- **附加跨节点复现性抽检**：在 `win2` 使用相同 `seed=260612`（`--start 0 --count 1`）独立渲染 `s0000260612`，与 `win1` 的 `before.png`/`after.png` SHA-256 完全一致（`before: 3ff421d6...`、`after: b7017b0a...`）；`win2` 本机另生成 `start=1000 --count 1000`（`s0000261612` ~ `s0000262611`）耗时 `4.3s`，`validate` 输出 `{"samples": 1000, "errors": []}`。
