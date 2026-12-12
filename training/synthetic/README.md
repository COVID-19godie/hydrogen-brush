# 单笔合成数据首轮

此版只生成隔离画布上的单笔油画控制样本，验证物理动作记录与前后画布配对。它不是临摹数据，也不代表完整小模型训练集。

Mac/Linux:

python -m training.synthetic.generate --out /path/to/dataset --count 10 --size 64 --seed 260612

每个样本含 before.png、after.png 和 manifest.jsonl 中一条动作、种子、运行时间及 SHA-256。编号由 seed 唯一确定，续跑会跳过 manifest 中已有编号。每节点应使用不同起始种子区间，最终合并前由校验工具检查重复编号和哈希。

首轮节点分工见 DATA-002。先用 10 条做节点环境和吞吐预检，之后再启动各 1000 条。不要写进 sessions/。
