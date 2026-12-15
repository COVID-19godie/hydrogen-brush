# TEST-001 · 跨作品基线复测

按独立原作留出（3 幅 Sorolla Museum 公开油画，未把裁剪当新作品），在固定预算（`budget=180`、`max_dim=384`、`llm_requests=0`）下运行 `examples.zero_llm_copy` 进行跨作品复测。

## 复测结果

| 作品 | 原图 | 尺寸 | 笔数 | 初始 MAE | 成品 MAE | 相对改善 | 耗时 (s) | 峰值 RSS (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `fountain` | `203931672_sorolla_museum_reflections_in_a_fountain.jpg` | 384×256 | 180 | 35.3079 | 21.3133 | 39.64% | 1.0254 | 251.98 |
| `fisherwomen` | `203924543_sorolla_museum_fisherwomen_on_the_beach_.jpg` | 384×236 | 180 | 40.3677 | 22.9136 | 43.24% | 0.4179 | 271.67 |
| `raquel` | `202128558_sorolla_museum_portrait_of_raquel_meller.jpg` | 328×384 | 180 | 28.6356 | 15.5504 | 45.70% | 0.4181 | 272.09 |

- **大模型请求数**：`0`（全流程离线运行，未调用任何 LLM/VLM）。
- **分阶段耗时与产物**：每幅均完成 `01 ground`（`oil_flat`）、`02 form`（`oil_flat`）、`03 detail`（`oil_impasto`）三阶段，各自在 `sessions/gemini/test001_<slug>/` 导出 `final.png`、`project.ora`、`trace.json` 与 `report.json`；完整汇总见 [summary.json](summary.json)。
- **最差案例**：`fountain`（相对改善仅 `39.64%`，`after_mae=21.3133`），原因是喷泉水花与树影碎斑高频纹理丰富，180 笔固定预算在粗中细三轮后尚不足以收口细碎高光与倒影边界。

## 盲评与局限

- 生成打乱顺序的匿名对照图 [blind_sheet.jpg](blind_sheet.jpg) 与对应解码表 [blind_key.json](blind_key.json) 并完成目检：3 幅均在 180 笔内准确建立主体色块与明暗大形，其中肖像与海滩大块面收敛较好，喷泉碎斑区细节仍偏概括。
- **局限**：本次盲评由执行模型自行目检匿名图板，未组织独立人类盲评打分；峰值 RSS 为同进程累计最大值（251.98–272.09 MiB），非三进程隔离测量。
