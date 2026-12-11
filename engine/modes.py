"""Extensible Workflow Modes (free / lineart / photo / copy / sketch_refine / relight / style_transfer).

Combines AI creative freedom levels with automatic preprocessing & structured constraints.
"""

from __future__ import annotations

from typing import Any

WORKFLOW_MODES: dict[str, dict[str, Any]] = {
    "free": {
        "label": "自由创作 (Free Creation)",
        "freedom": "high",
        "ref_display": "none",
        "auto_analyze": False,
        "lock_palette": False,
        "compare_ref_qa": False,
        "guidance": "无参考图限制，AI 自由完成构图、铺色、笔触与全局光影。",
    },
    "lineart": {
        "label": "线稿上色 (Lineart Coloring)",
        "freedom": "medium",
        "ref_display": "lineart",
        "auto_analyze": True,
        "lock_palette": False,
        "compare_ref_qa": False,
        "guidance": "已置入透明顶层线稿并提取封闭分区，请用 selection('region', id=...) 锁区上色后调用 set_light + shade_regions。",
    },
    "photo": {
        "label": "画照片 / 写生 (Photo Painting)",
        "freedom": "medium",
        "ref_display": "sketch_hidden",
        "auto_analyze": True,
        "lock_palette": False,
        "compare_ref_qa": False,
        "guidance": "已提取照片结构轮廓与参考色板，请按目标画风的物理笔刷重新绘制，允许艺术化取舍与光影再造。",
    },
    "copy": {
        "label": "完全临摹 (Strict Copy / Master Study)",
        "freedom": "low",
        "ref_display": "sketch_faint",
        "auto_analyze": True,
        "lock_palette": True,
        "compare_ref_qa": True,
        "guidance": "严格临摹模式：已锁定参考图色板与封闭分区，请高保真还原构图、色彩与光影，并在 inspect 时核对参考图差异。",
    },
    "sketch_refine": {
        "label": "草图精修 (Sketch Refinement)",
        "freedom": "medium_high",
        "ref_display": "sketch_faint",
        "auto_analyze": True,
        "lock_palette": False,
        "compare_ref_qa": False,
        "guidance": "已保留淡草图底稿，请在草图结构基础上补全清晰线条、体积与光影层次。",
    },
    "relight": {
        "label": "纯重打光 (Relight Existing Art)",
        "freedom": "low",
        "ref_display": "base_image",
        "auto_analyze": True,
        "lock_palette": False,
        "compare_ref_qa": False,
        "guidance": "重打光模式：原图已置入底色层，请直接调用 set_light + shade_regions / glow 重新布光。",
    },
    "style_transfer": {
        "label": "风格转绘 (Style Transfer)",
        "freedom": "medium",
        "ref_display": "sketch_hidden",
        "auto_analyze": True,
        "lock_palette": False,
        "compare_ref_qa": False,
        "guidance": "风格转绘模式：保留参考图构图与分区骨架，但完全改用目标画风的色板、纸纹与笔刷重新演绎。",
    },
}


def resolve_workflow_mode(mode: str | None, instruction: str | None = None) -> dict[str, Any]:
    """Resolve workflow mode config, allowing extensible custom modes & natural-language instructions."""
    key = (mode or "free").strip().lower()
    if key in WORKFLOW_MODES:
        spec = dict(WORKFLOW_MODES[key])
        spec["mode"] = key
    else:
        # Graceful fallback for custom user-coined modes
        spec = {
            "mode": key,
            "label": f"自定义模式 ({key})",
            "freedom": "medium",
            "ref_display": "sketch_faint",
            "auto_analyze": True,
            "lock_palette": False,
            "compare_ref_qa": False,
            "guidance": f"自定义模式 '{key}'：按用户自然语言指令执行。",
        }
    if instruction:
        spec["instruction"] = instruction.strip()
        spec["guidance"] = f"{spec['guidance']} | 指令: {spec['instruction']}"
    return spec


def list_workflow_modes() -> dict[str, dict[str, Any]]:
    return {k: dict(v) for k, v in WORKFLOW_MODES.items()}
