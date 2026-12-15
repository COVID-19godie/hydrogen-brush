from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine import agent_log, experience
from tools.promote_exp_drafts import promote_drafts


def test_search_and_show_two_stage(tmp_path, monkeypatch):
    exp_dir = tmp_path / "experience"
    monkeypatch.setenv("BRUSH_EXPERIENCE_DIR", str(exp_dir))

    r1 = experience.add_card(
        title="五官反复修正越改越歪时先退回结构定位",
        trigger="五官、手部反复修正仍显歪斜",
        suggestion="先缩小看整体比例，必要时新建草稿层重定中轴线",
        category="troubleshooting",
        medium="all",
        tags=["五官", "手部", "结构"],
        card_id="exp-test-face",
    )
    assert r1["stored_in"] == "experience_library"

    experience.add_card(
        title="油画湿画必须在同一层操作",
        trigger="湿画或刮画带不起颜色",
        suggestion="在已有湿颜料的同一层操作",
        category="technique",
        medium="oil",
        tags=["油画", "湿画", "刮画"],
        card_id="exp-test-wet",
    )

    res = experience.search_cards("五官 反复修正", limit=3)
    assert experience.ADVICE_NOTICE in res["advice_notice"]
    assert res["results"][0]["id"] == "exp-test-face"
    assert "suggestion" not in res["results"][0]  # summary only

    full = experience.show_card("exp-test-face")
    assert "重定中轴线" in full["card"]["suggestion"]


def test_readonly_draft_routing_and_promotion(tmp_path, monkeypatch):
    exp_dir = tmp_path / "experience"
    sess_dir = tmp_path / "sessions"
    monkeypatch.setenv("BRUSH_EXPERIENCE_DIR", str(exp_dir))
    monkeypatch.setenv("BRUSH_SESSIONS_DIR", str(sess_dir))
    monkeypatch.setenv("BRUSH_EXPERIENCE_READONLY", "1")

    res = experience.add_card(
        title="逆光发丝边缘柔化技巧",
        trigger="逆光人物头发边缘太死板",
        suggestion="用低不透明度暖色轻扫亮边，保留暗部轮廓",
        category="technique",
        medium="oil",
        tags=["逆光", "发丝"],
        author_ai="workbuddy",
        source_session="sunset_girl",
        card_id="exp-test-rim",
    )
    assert res["stored_in"] == "session_draft"
    draft_path = Path(res["path"])
    assert draft_path.exists()
    assert "exp_drafts" in str(draft_path)

    # Now promote in writable mode
    monkeypatch.delenv("BRUSH_EXPERIENCE_READONLY")
    promo = promote_drafts(sessions_root=sess_dir)
    assert len(promo["promoted"]) == 1
    assert promo["promoted"][0]["id"] == "exp-test-rim"
    assert (exp_dir / "cards" / "exp-test-rim.md").exists()
    assert not draft_path.exists()


def test_feedback_updates_counts(tmp_path, monkeypatch):
    exp_dir = tmp_path / "experience"
    monkeypatch.setenv("BRUSH_EXPERIENCE_DIR", str(exp_dir))
    experience.add_card(
        title="测试反馈卡片",
        trigger="测试触发",
        suggestion="测试建议",
        card_id="exp-test-fb",
    )
    fb = experience.record_feedback("exp-test-fb", helpful=True)
    assert fb["helpful"] == 1
    assert fb["skipped"] == 0


def test_status_md_finish_no_forced_exp_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_log, "LOG_ROOT", tmp_path / "logs")
    agent_log.record("gemini", "demo_art", "brush_cli.py", "init", ["init"], True, "ok", paint=True)
    agent_log.record("gemini", "demo_art", "brush_cli.py", "finish", ["finish"], True, "ok", paint=True)
    st = (tmp_path / "logs" / "gemini" / "demo_art.status.md").read_text(encoding="utf-8")
    assert "经验沉淀（finish 后二选一）" not in st
    assert "尚未执行：记录质检 qa-log" not in st
    assert "尚未执行：分析参考图 analyze-ref" not in st
