# 作品路径与命名规范（DATA-006）

## 1. 一作一目录结构

所有新增画室输出统一落在 `sessions/<ai_name>/<session_id>/` 下：

```text
sessions/<ai_name>/<session_id>/
  work_meta.json        # 作品元数据（init 时生成，finish 时更新 stage=final）
  intermediate/         # 过程帧、inspect.png、qa_history.jsonl
  final/                # final.png、project.ora、trace.json、fingerprint.json、layers/
```

## 2. `work_meta.json` 核心字段

| 字段 | 说明 | 示例 |
|---|---|---|
| `schema` | 元数据版本 | `work_meta_v1` |
| `session_id` | 唯一作品目录编号 | `monet_parasol_v1` |
| `title` | 作品标题 | `撑阳伞的女人` |
| `source` | 原作/输入来源（区分授权或外部来源） | `open_oil:202128558` / `studio` / `external` |
| `ai_name` | 目录归属模型标签 | `gemini` |
| `model_name` | 真实底层模型名称 | `gemini-4-hydrogen` |
| `stage` | 当前阶段 | `sketch` / `underpaint` / `detail` / `final` |
| `version` | 版本号 | `v1` |
| `external_image` | 是否外部生成图（`true` 表示非本画室逐笔生成） | `false` |

## 3. 编号冲突检测与旧作品兼容

1. **编号冲突检测**：未传入 `allow_overwrite=true`（CLI `--allow-overwrite`）时，若默认目标目录 `sessions/<ai_name>/<session_id>` 已存在且非空，或显式 `out_dir` 中已存在不同 `session_id` 的 `work_meta.json`，`/sessions/init` 返回 **HTTP 409** 拒绝覆盖。
2. **外部生成图区分**：外部生成或导入的非笔触成品必须显式标记 `--external-image`（`external_image: true`），避免混入画室轨迹训练集。
3. **旧作品只读兼容**：历史 `sessions/` 目录中缺少 `work_meta.json` 的旧作品保持只读兼容，不强制迁移或改写原目录。
