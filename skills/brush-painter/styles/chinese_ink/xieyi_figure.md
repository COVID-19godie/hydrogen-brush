# Sub-Guide: `chinese_ink / xieyi_figure` (写意人物)

- **先有草稿再写意**：优先生成构图草稿并 `reference` + `analyze-ref` 锁定头身比（约 6.5–7 头身）与重心。
- **衣纹笔法**：`calligraphy`（`2.8–5.0px`）钉头起笔、中段行笔、鼠尾收锋，衣褶随风向与动态走，避免封闭死线。
- **衣袍铺墨**：用 **`c.ink_wash('midground', points=..., color=..., opacity=0.38, end_opacity=0.06, grad_from=..., grad_to=...)`** 沿受光/背光方向做出浓淡自然过渡的湿墨体积，**禁止用粗笔刷戳圆点**。
- **五官与须发**：斗笠下留出阴影层次；面部轮廓、眼眉、长须用 `pencil`（`1.2–1.8px`）简笔点睛；手掌与竹杖必须真实接合并接地。
