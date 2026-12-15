"""On-demand external experience library for Hydrogen Brush.

Design principles:
1. Separation of distillation and loading: cards live in ``experience/cards/``
   and are never injected into the default artist prompt.
2. Suggestions only: cards carry trigger conditions, applicability, and
   counter-examples; they never become mandatory rules.
3. Artist has final say: two-stage retrieval (``search`` returns top-K
   summaries, ``show`` returns one full card).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EXPERIENCE_DIR = ROOT_DIR / "experience"
ADVICE_NOTICE = "经验仅作建议，不构成强制规则；画师拥有最终决策权。"

VALID_CATEGORIES = ("technique", "troubleshooting", "subject", "composition")
VALID_STATUSES = ("draft", "active", "deprecated")


def experience_dir() -> Path:
    return Path(os.environ.get("BRUSH_EXPERIENCE_DIR", str(DEFAULT_EXPERIENCE_DIR))).resolve()


def cards_dir() -> Path:
    return experience_dir() / "cards"


def index_path() -> Path:
    return experience_dir() / "index.json"


def _is_readonly_env() -> bool:
    if os.environ.get("BRUSH_EXPERIENCE_READONLY", "").strip().lower() in ("1", "true", "yes"):
        return True
    cdir = cards_dir()
    if cdir.exists():
        return not os.access(cdir, os.W_OK)
    parent = experience_dir()
    if parent.exists():
        return not os.access(parent, os.W_OK)
    return not os.access(ROOT_DIR, os.W_OK)


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff_-]+", "-", text.strip().lower()).strip("-")
    if not s:
        s = f"card-{int(time.time())}"
    # Keep ASCII-safe filename if possible, otherwise hash suffix for uniqueness
    ascii_part = re.sub(r"[^a-z0-9_-]+", "-", s).strip("-")
    if len(ascii_part) >= 4:
        return ascii_part[:48]
    import hashlib
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    prefix = ascii_part or "exp"
    return f"{prefix}-{digest}"


def tokenize(text: str) -> list[str]:
    """Zero-dependency bilingual tokenizer: lowercase ASCII words + CJK unigrams & bigrams."""
    if not text:
        return []
    tokens: list[str] = []
    # ASCII / alphanumeric words
    for w in re.findall(r"[a-z0-9_]+", text.lower()):
        tokens.append(w)
    # CJK runs -> unigrams + bigrams
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])
    return tokens


@dataclass
class ExperienceCard:
    id: str
    title: str
    category: str = "troubleshooting"
    medium: str = "all"
    tags: list[str] = field(default_factory=list)
    status: str = "active"
    helpful: int = 0
    skipped: int = 0
    created: str = ""
    updated: str = ""
    author_ai: str = ""
    source_session: str = ""
    trigger: str = ""
    conditions: str = ""
    suggestion: str = ""
    boundaries: str = ""
    path: str = ""

    def to_markdown(self) -> str:
        tags_str = ", ".join(self.tags)
        frontmatter = [
            "---",
            f"id: {self.id}",
            f"title: {self.title}",
            f"category: {self.category}",
            f"medium: {self.medium}",
            f"tags: [{tags_str}]",
            f"status: {self.status}",
            f"helpful: {self.helpful}",
            f"skipped: {self.skipped}",
            f"created: {self.created}",
            f"updated: {self.updated}",
            f"author_ai: {self.author_ai}",
            f"source_session: {self.source_session}",
            "---",
            "",
            "## 触发场景",
            self.trigger.strip() or "（未填写）",
            "",
            "## 适用条件",
            self.conditions.strip() or "通用",
            "",
            "## 建议做法",
            self.suggestion.strip() or "（未填写）",
            "",
            "## 已知边界与反例",
            self.boundaries.strip() or "仅作参考建议，画师可根据画面需要自由取舍。",
            "",
        ]
        return "\n".join(frontmatter)

    def to_index_entry(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "medium": self.medium,
            "tags": self.tags,
            "status": self.status,
            "helpful": self.helpful,
            "skipped": self.skipped,
            "created": self.created,
            "updated": self.updated,
            "author_ai": self.author_ai,
            "source_session": self.source_session,
            "trigger": self.trigger,
            "conditions": self.conditions,
            "suggestion": self.suggestion,
            "boundaries": self.boundaries,
            "path": self.path,
        }


def parse_card(path: Path) -> ExperienceCard:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", raw, flags=re.DOTALL)
    if m:
        fm_text, body = m.group(1), m.group(2)
        for line in fm_text.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if v.startswith("[") and v.endswith("]"):
                inner = v[1:-1].strip()
                meta[k] = [x.strip().strip("\"'") for x in inner.split(",") if x.strip()] if inner else []
            elif k in ("helpful", "skipped"):
                try:
                    meta[k] = int(v)
                except ValueError:
                    meta[k] = 0
            else:
                meta[k] = v.strip("\"'")

    sections: dict[str, str] = {}
    current_sec = ""
    buf: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if current_sec:
                sections[current_sec] = "\n".join(buf).strip()
            current_sec = line[3:].strip()
            buf = []
        else:
            buf.append(line)
    if current_sec:
        sections[current_sec] = "\n".join(buf).strip()

    return ExperienceCard(
        id=str(meta.get("id") or path.stem),
        title=str(meta.get("title") or path.stem),
        category=str(meta.get("category") or "troubleshooting"),
        medium=str(meta.get("medium") or "all"),
        tags=list(meta.get("tags") or []),
        status=str(meta.get("status") or "active"),
        helpful=int(meta.get("helpful") or 0),
        skipped=int(meta.get("skipped") or 0),
        created=str(meta.get("created") or ""),
        updated=str(meta.get("updated") or ""),
        author_ai=str(meta.get("author_ai") or ""),
        source_session=str(meta.get("source_session") or ""),
        trigger=sections.get("触发场景", ""),
        conditions=sections.get("适用条件", ""),
        suggestion=sections.get("建议做法", ""),
        boundaries=sections.get("已知边界与反例", ""),
        path=str(path),
    )


def rebuild_index() -> dict[str, Any]:
    cdir = cards_dir()
    entries: list[dict[str, Any]] = []
    if cdir.exists():
        for p in sorted(cdir.glob("*.md")):
            try:
                card = parse_card(p)
                entries.append(card.to_index_entry())
            except Exception:
                continue
    payload = {
        "version": 1,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(entries),
        "cards": entries,
    }
    ipath = index_path()
    ipath.parent.mkdir(parents=True, exist_ok=True)
    ipath.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _load_index() -> list[dict[str, Any]]:
    ipath = index_path()
    cdir = cards_dir()
    if ipath.exists():
        try:
            data = json.loads(ipath.read_text(encoding="utf-8"))
            cards = data.get("cards", [])
            # Auto-refresh if card count drifted
            if cdir.exists() and len(list(cdir.glob("*.md"))) != len(cards):
                return rebuild_index()["cards"]
            return cards
        except Exception:
            pass
    if cdir.exists():
        return rebuild_index()["cards"]
    return []


def _card_weighted_tokens(card: dict[str, Any]) -> Counter[str]:
    tf: Counter[str] = Counter()
    for t in tokenize(card.get("title", "")):
        tf[t] += 3
    for tag in card.get("tags", []):
        for t in tokenize(str(tag)):
            tf[t] += 3
    for t in tokenize(card.get("trigger", "")):
        tf[t] += 2
    for t in tokenize(card.get("conditions", "")):
        tf[t] += 1
    for t in tokenize(card.get("suggestion", "")):
        tf[t] += 1
    return tf


def search_cards(
    query: str,
    *,
    medium: str | None = None,
    category: str | None = None,
    limit: int = 5,
    include_deprecated: bool = False,
) -> dict[str, Any]:
    cards = _load_index()
    if not include_deprecated:
        cards = [c for c in cards if c.get("status", "active") != "deprecated"]
    if category:
        cards = [c for c in cards if c.get("category") == category]

    q_tokens = tokenize(query)
    if not cards:
        return {"advice_notice": ADVICE_NOTICE, "query": query, "total_indexed": 0, "results": []}

    if not q_tokens:
        # Fallback: return top by helpfulness
        ranked = sorted(cards, key=lambda c: (c.get("helpful", 0) - 0.5 * c.get("skipped", 0)), reverse=True)[:limit]
        return {
            "advice_notice": ADVICE_NOTICE,
            "query": query,
            "total_indexed": len(cards),
            "results": [_summarize(c, score=0.0) for c in ranked],
        }

    docs_tf = [_card_weighted_tokens(c) for c in cards]
    doc_lens = [sum(tf.values()) or 1 for tf in docs_tf]
    avgdl = sum(doc_lens) / len(doc_lens)
    n_docs = len(cards)

    df: Counter[str] = Counter()
    for tf in docs_tf:
        for tok in tf:
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, dict[str, Any]]] = []

    for card, tf, dl in zip(cards, docs_tf, doc_lens):
        score = 0.0
        for qt in set(q_tokens):
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (f * (k1 + 1.0)) / denom

        if score <= 0.0:
            continue

        # Medium affinity boost
        c_med = str(card.get("medium") or "all").lower()
        if medium:
            m_low = medium.lower()
            if c_med == m_low:
                score *= 1.25
            elif c_med != "all":
                score *= 0.75

        # Gentle helpfulness nudge (never overrides relevance)
        net_help = max(-2, min(10, int(card.get("helpful", 0)) - int(card.get("skipped", 0))))
        score *= 1.0 + 0.03 * net_help
        scored.append((score, card))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = [_summarize(c, score=round(s, 3)) for s, c in scored[:limit]]
    return {
        "advice_notice": ADVICE_NOTICE,
        "query": query,
        "total_indexed": len(cards),
        "results": top,
    }


def _summarize(card: dict[str, Any], score: float) -> dict[str, Any]:
    trig = str(card.get("trigger") or "").strip().replace("\n", " ")
    bound = str(card.get("boundaries") or "").strip().replace("\n", " ")
    return {
        "id": card["id"],
        "title": card["title"],
        "category": card.get("category", "troubleshooting"),
        "medium": card.get("medium", "all"),
        "tags": card.get("tags", []),
        "status": card.get("status", "active"),
        "helpful": card.get("helpful", 0),
        "score": score,
        "trigger_preview": trig[:120] + ("…" if len(trig) > 120 else ""),
        "boundary_hint": bound[:80] + ("…" if len(bound) > 80 else ""),
    }


def show_card(card_id: str) -> dict[str, Any]:
    cards = _load_index()
    match = next((c for c in cards if c["id"] == card_id), None)
    if not match:
        p = cards_dir() / f"{card_id}.md"
        if p.exists():
            match = parse_card(p).to_index_entry()
    if not match:
        raise FileNotFoundError(f"Experience card not found: {card_id}")
    return {
        "advice_notice": ADVICE_NOTICE,
        "card": match,
    }


def list_cards(*, category: str | None = None, medium: str | None = None, status: str | None = None) -> dict[str, Any]:
    cards = _load_index()
    if category:
        cards = [c for c in cards if c.get("category") == category]
    if medium:
        cards = [c for c in cards if c.get("medium") in (medium, "all")]
    if status:
        cards = [c for c in cards if c.get("status") == status]
    return {
        "advice_notice": ADVICE_NOTICE,
        "count": len(cards),
        "cards": [_summarize(c, score=0.0) for c in cards],
    }


def add_card(
    *,
    title: str,
    trigger: str,
    suggestion: str,
    category: str = "troubleshooting",
    medium: str = "all",
    tags: list[str] | None = None,
    conditions: str = "通用",
    boundaries: str = "仅作参考建议，画师可根据画面需要自由取舍。",
    author_ai: str = "",
    source_session: str = "",
    card_id: str | None = None,
    sessions_root: Path | None = None,
    draft_only: bool = False,
) -> dict[str, Any]:
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Invalid category '{category}', expected one of {VALID_CATEGORIES}")

    today = time.strftime("%Y-%m-%d")
    cid = card_id or _slugify(title)
    tags_list = [t.strip() for t in (tags or []) if t.strip()]

    # Check for similar existing cards first (dedup hint)
    similar = search_cards(f"{title} {trigger} {' '.join(tags_list)}", limit=3).get("results", [])
    similar_hints = [s for s in similar if s["id"] != cid and s["score"] >= 1.5]

    card = ExperienceCard(
        id=cid,
        title=title.strip(),
        category=category,
        medium=medium.strip() or "all",
        tags=tags_list,
        status="draft" if (draft_only or _is_readonly_env()) else "active",
        helpful=0,
        skipped=0,
        created=today,
        updated=today,
        author_ai=author_ai,
        source_session=source_session,
        trigger=trigger.strip(),
        conditions=conditions.strip(),
        suggestion=suggestion.strip(),
        boundaries=boundaries.strip(),
    )

    if draft_only or _is_readonly_env():
        s_root = sessions_root or Path(os.environ.get("BRUSH_SESSIONS_DIR", str(ROOT_DIR / "sessions"))).resolve()
        ai_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", (author_ai or "unknown").strip()).strip("._-") or "unknown"
        sess_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", (source_session or "general").strip()).strip("._-") or "general"
        out_dir = s_root / ai_dir / sess_dir / "exp_drafts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{cid}.md"
        card.path = str(out_path)
        out_path.write_text(card.to_markdown(), encoding="utf-8")
        return {
            "ok": True,
            "stored_in": "session_draft",
            "id": cid,
            "path": str(out_path),
            "similar_existing": similar_hints,
        }

    cdir = cards_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    out_path = cdir / f"{cid}.md"
    if out_path.exists():
        existing = parse_card(out_path)
        card.created = existing.created or today
        card.helpful = existing.helpful
        card.skipped = existing.skipped
    card.path = str(out_path)
    out_path.write_text(card.to_markdown(), encoding="utf-8")
    rebuild_index()
    return {
        "ok": True,
        "stored_in": "experience_library",
        "id": cid,
        "path": str(out_path),
        "similar_existing": similar_hints,
    }


def record_feedback(card_id: str, *, helpful: bool) -> dict[str, Any]:
    p = cards_dir() / f"{card_id}.md"
    if not p.exists():
        raise FileNotFoundError(f"Experience card not found: {card_id}")
    card = parse_card(p)
    if helpful:
        card.helpful += 1
    else:
        card.skipped += 1
    card.updated = time.strftime("%Y-%m-%d")
    p.write_text(card.to_markdown(), encoding="utf-8")
    rebuild_index()
    return {
        "ok": True,
        "id": card.id,
        "helpful": card.helpful,
        "skipped": card.skipped,
    }
