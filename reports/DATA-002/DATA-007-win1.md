# DATA-007 · win1 生成 1,000 条单笔基准样本报告

- **节点**：`win1`（`DESKTOP-KN2PEIO` / `<LAN_IP>`，NVIDIA GeForce RTX 5060 + 16GB RAM）
- **仓库与环境**：
  - 仓库路径：`C:\Users\zmg\AppData\Local\HydrogenBrush\repo`（分支 `codex/DATA-002-synth`，提交 `845278d`）
  - Python 环境：`C:\Users\zmg\AppData\Local\HydrogenBrush\repo\.venv\Scripts\python.exe`（Python 3.12，`numpy`、`pillow`、`opencv-python-headless`）
- **输出目录**：`C:\Users\zmg\AppData\Local\HydrogenBrush\synthetic\win1`（独立目录，未写入 `sessions/`）
- **执行命令**：
  ```powershell
  .\.venv\Scripts\python.exe -m training.synthetic.generate --out $env:LOCALAPPDATA\HydrogenBrush\synthetic\win1 --count 1000 --start 0 --size 64 --seed 260612
  .\.venv\Scripts\python.exe -m training.synthetic.validate $env:LOCALAPPDATA\HydrogenBrush\synthetic\win1
  ```
- **固定种子与样本区间**：`seed=260612`，`start=0`，`count=1000`（`s0000260612` ~ `s0000261611`，`64×64` RGB）
- **性能与体积**：
  - 生成耗时：`6.55s`（含续跑跳过首轮 10 条预检，吞吐约 `151 ~ 153 samples/s`；单条耗时 `2ms ~ 28ms`）
  - 存储体积：`2,001` 个文件（`1000` 对 `before.png`/`after.png` + `manifest.jsonl`），共 `1,213,502` 字节（约 `1.16 MiB`）
- **校验结果**：`{"samples": 1000, "errors": []}`
