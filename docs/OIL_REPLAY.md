# OIL-001 油画局部试画记录与回放

从项目根目录运行。两条命令的输出目录均须是新目录。底画目录可直接包含 review.ora、labels.png 和 regions.json，也可按 final 和 intermediate 分层存放。复现本地案例需要原始 reference.png 和对应分区底画。

```sh
.venv/bin/python -m examples.oil_techniques reference.png sessions/chatgpt/monet_structure sessions/chatgpt/oil001c --region parasol
.venv/bin/python -m engine.techniques.replay reference.png sessions/chatgpt/monet_structure sessions/chatgpt/oil001c/trace.jsonl sessions/chatgpt/oil001_replay
.venv/bin/python -m pytest -q tests/test_oil_replay.py tests/test_sequences.py
```

## trace.jsonl 格式

每个事件追加一行并执行 fsync。保留原有 report.json 作为评分与决策摘要。

- start 保存 hydrogen.oil v1、运行参数、引擎 Python 源码和四个输入文件的 SHA-256。需另行保留原始输入。任一引擎 Python 文件变化都会阻止回放。
- stroke_batch 保存区域标签编号、目标层、技法、笔刷和展开后的笔触参数。缺省种子按批内从零开始的索引补齐。记录的是交给油画引擎的路径，内部插值由引擎重算。
- trial 和 applied 保存各步实际绘制数量。undone 丢弃整组试画。只有 accepted 才提交此前连续的 applied 步骤。回放跳过撤销组，不重新规划或评分。
- failed 表示异常。finish 保存之前所有行的摘要、图层属性、逐层 RGBA 和油层数组及合成 RGB 的摘要。缺少完整结束记录、输入不符、笔数不符或结果有差异时拒绝交付。中断日志可用于诊断，不支持断点续画。

## 本地验证

莫奈阳伞区域接受两组，共 287 笔，其中一组使用多步技法。合成 RGB、图层及油层按字节核对，容差为零。两份 PNG 的 SHA-256 均为 d67f06fe0ab3b20776b55be6b155f1863e738b248fd5fc7eb4859700a2a498eb。两个 ORA 的条目名称及解压内容完全一致。上述测试共 7 项通过，覆盖回放、输入变化、日志截断及试画回退。

范围限于 examples.oil_techniques。普通画室 trace.json、batch_script 和数位板原始事件不在本记录中。原生库及依赖版本未单独锁定，跨环境回放仍需通过结果校验。
