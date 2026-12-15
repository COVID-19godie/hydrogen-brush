"""Headless Blender runner with backend abstraction (local | win | macmini)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_LOCAL_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


@dataclass
class BlenderRunResult:
    ok: bool
    returncode: int
    backend: str
    blender_bin: str
    stdout: str
    stderr: str
    payload: dict[str, Any] | None = None


def resolve_blender_bin(explicit: str | None = None) -> str:
    candidates = [
        explicit,
        os.environ.get("BRUSH_BLENDER_BIN"),
        DEFAULT_LOCAL_BLENDER,
        shutil.which("blender"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError(
        "Blender binary not found. Set BRUSH_BLENDER_BIN or install Blender at /Applications/Blender.app."
    )


def run_blender_script(
    script_path: str | Path,
    *,
    args: dict[str, Any] | None = None,
    backend: str = "local",
    blender_bin: str | None = None,
    timeout: float = 180.0,
) -> BlenderRunResult:
    """Execute a bpy Python script inside headless Blender and parse JSON marker output."""
    if backend != "local":
        raise NotImplementedError(
            f"Remote backend '{backend}' is reserved for Phase 2+ cluster dispatch; use backend='local' for now."
        )

    bin_path = resolve_blender_bin(blender_bin)
    script = Path(script_path).resolve()
    if not script.exists():
        raise FileNotFoundError(f"Blender script not found: {script}")

    cmd = [bin_path, "-b", "--factory-startup", "-noaudio", "--python", str(script), "--"]
    if args is not None:
        cmd.extend(["--args-json", json.dumps(args, ensure_ascii=False)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )

    payload: dict[str, Any] | None = None
    marker = "__ANATOMY_JSON__:"
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            raw = line[len(marker) :].strip()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = None

    return BlenderRunResult(
        ok=(proc.returncode == 0),
        returncode=proc.returncode,
        backend=backend,
        blender_bin=bin_path,
        stdout=proc.stdout,
        stderr=proc.stderr,
        payload=payload,
    )
