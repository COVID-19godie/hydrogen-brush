# DATA-001 训练数据与真实输入清点报告

> 生成时间：2026-12-13  
> 分支：`gemini/DATA-001-inventory`  
> 范围：只读清点 `references/open_oil/`、`sessions/`（81 个作品目录）与 `experiments/`（7 个历史实验目录），不修改任何历史作品或他人工作区。

---

## 一、核心统计汇总

| 类别 | `sessions/` (81) | `experiments/` (7) | `references/open_oil/` (20) | 合计 / 说明 |
|---|---:|---:|---:|---|
| **有效**（输入+轨迹+已知授权） | 0 | 0 | — | `open_oil` 20 张已授权原作尚未生成对应轨迹；`sessions/` 尚缺授权字段 |
| **缺输入**（有轨迹，无参考图） | 8 | 7 | — | 共 15 项（含早期自创/CLI 测试） |
| **缺笔**（有参考图，无轨迹/日志） | 5 | 0 | 20 | `sessions/` 5 项；`open_oil` 20 张为待临摹纯参考图 |
| **授权未知**（有输入+轨迹，无授权元数据） | 27 | 0 | 0 | `fingerprint.json` 未记录 `license`/`source_license` |
| **仅成图**（无输入且无轨迹） | 41 | 0 | — | 仅留存成品图或 `.ora` |
| **重复项**（参考图 SHA-256 重复） | 3 组 | 0 | 0 | `open_oil` 20 项 `sha256` 与 `dhash` 均唯一 |

### 颜料状态（`.ora` / `.oil` 通道）
- `sessions/` 81 个目录中：**50 个**含 `.ora` 分层工程，其中 **22 个**包含 `.png.oil` 厚度/湿度通道，**59 个**不含 `.oil` 通道。
- `references/open_oil/manifest.json`：**20 张**真实油画原作全部存在且校验完整，授权均为 `Public Domain (Wikimedia Commons)`，无重复。

---

## 二、按原作归组（`sessions/` 81 项）

| 原作 / 专题组 | 数量 | 状态分布 |
|---|---:|---|
| `monet_parasol`（含 `reference.png` 对照系列） | 22 | 仅成图 22 |
| `ink_studies`（水墨线稿/人物/江雪） | 12 | 授权未知 7、仅成图 4、缺输入 1 |
| `watercolor_studies`（水彩/雏菊） | 10 | 授权未知 4、仅成图 3、缺笔 2、缺输入 1 |
| `oil_kernel_studies`（`oil001*` / `oil_*`） | 6 | 仅成图 6 |
| `cel_studies`（赛璐珞） | 4 | 授权未知 4 |
| `starry_night`（星夜） | 4 | 缺笔 3、授权未知 1 |
| `girl_with_pearl_earring`（戴珍珠耳环的少女） | 2 | 授权未知 2 |
| `mona_lisa_gioconda`（蒙娜丽莎） | 2 | 授权未知 1、仅成图 1 |
| 其余单作/测试目录（19 组，每组 1 项） | 19 | 授权未知 8、仅成图 5、缺输入 6 |

---

## 三、重复项明细（按参考图 SHA-256）

1. `8ae34bc0c4de`：`chatgpt/ink_line_01` 与 `chatgpt/wc_line_04`
2. `1a7c3c38026a`：`chatgpt/ink_line_02` 与 `chatgpt/ink_line_03`
3. `bddf9f26f535`：`minimax/starry_night_copy_v2` 与 `minimax/starry_night_copy_v3`

---

## 四、问题与后续建议

1. **授权元数据缺失导致有效样本为 0**：`sessions/` 中有 27 项已同时具备参考图与轨迹/日志，仅因 `fingerprint.json` 缺少 `license` / `source_id` 字段而被归为`授权未知`。建议在 `DATA-006` 路径与命名规范中强制写入来源与授权字段。
2. **20 张 `open_oil` 公有领域原作已就绪**：`references/open_oil/` 20 张原作均已核对 `Public Domain (Wikimedia Commons)` 授权与唯一哈希，可直接作为后续 `COPY-007`~`COPY-026` 及 `DATA-002`~`DATA-004` 的合法真实输入。
