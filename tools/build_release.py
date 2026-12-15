#!/usr/bin/env python3
"""Build a read-only release channel copy and audit studio output isolation."""

from __future__ import annotations

import argparse
import os
import shutil
import stat
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RELEASE_ITEMS = (
    "brush_cli.py",
    "pyproject.toml",
    "README.md",
    "README.zh-CN.md",
    "engine",
    "skills",
)
IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store")


def _chmod_readonly(path: Path) -> None:
    """Remove all write bits on files and directories (bottom-up for dirs)."""
    for dirpath, _, filenames in os.walk(path, topdown=False):
        dp = Path(dirpath)
        for fn in filenames:
            fp = dp / fn
            mode = fp.stat().st_mode
            fp.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        dmode = dp.stat().st_mode
        dp.chmod(dmode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _chmod_writable_tree(path: Path) -> None:
    """Restore owner write bits before replacing an existing release tree."""
    if not path.exists():
        return
    for dirpath, _, filenames in os.walk(path, topdown=True):
        dp = Path(dirpath)
        dp.chmod(dp.stat().st_mode | stat.S_IWUSR)
        for fn in filenames:
            fp = dp / fn
            fp.chmod(fp.stat().st_mode | stat.S_IWUSR)


def build_readonly_release(dest: Path, *, source: Path = ROOT_DIR) -> Path:
    """Copy runtime engine/CLI into ``dest`` and lock every file/dir read-only."""
    dest = dest.resolve()
    if dest == source.resolve():
        raise ValueError("Release destination must not overwrite the development repo")
    if dest.exists():
        _chmod_writable_tree(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    for name in RELEASE_ITEMS:
        src = source / name
        if not src.exists():
            continue
        dst = dest / name
        if src.is_dir():
            shutil.copytree(src, dst, ignore=IGNORE_PATTERNS)
        else:
            shutil.copy2(src, dst)

    _chmod_readonly(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build read-only release channel for Hydrogen Brush")
    parser.add_argument("--dest", type=Path, required=True, help="Target directory for read-only release build")
    args = parser.parse_args()
    out = build_readonly_release(args.dest)
    print(f"RELEASE_READONLY_OK: {out}")


if __name__ == "__main__":
    main()
