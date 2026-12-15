#!/usr/bin/env python3
"""Promote experience draft cards from sessions/*/*/exp_drafts/*.md into experience/cards/."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine import experience


def promote_drafts(*, sessions_root: Path, dry_run: bool = False, keep_draft: bool = False) -> dict:
    draft_files = sorted(sessions_root.glob("*/*/exp_drafts/*.md"))
    promoted: list[dict] = []
    skipped: list[dict] = []
    cdir = experience.cards_dir()
    cdir.mkdir(parents=True, exist_ok=True)

    for src in draft_files:
        card = experience.parse_card(src)
        dest = cdir / f"{card.id}.md"
        if dest.exists():
            skipped.append({"draft": str(src), "id": card.id, "reason": "card_id_already_exists"})
            continue
        if not keep_draft and card.status == "draft":
            card.status = "active"
        card.updated = time.strftime("%Y-%m-%d")
        card.path = str(dest)
        if not dry_run:
            dest.write_text(card.to_markdown(), encoding="utf-8")
            done_dir = src.parent / "promoted"
            done_dir.mkdir(parents=True, exist_ok=True)
            src.rename(done_dir / src.name)
        promoted.append({"id": card.id, "title": card.title, "dest": str(dest)})

    if promoted and not dry_run:
        experience.rebuild_index()

    return {"dry_run": dry_run, "promoted": promoted, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote session experience drafts into experience/cards/")
    parser.add_argument("--sessions-dir", default=str(ROOT_DIR / "sessions"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-draft", action="store_true")
    args = parser.parse_args()
    res = promote_drafts(sessions_root=Path(args.sessions_dir).resolve(), dry_run=args.dry_run, keep_draft=args.keep_draft)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
