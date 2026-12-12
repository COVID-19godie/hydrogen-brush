#!/usr/bin/env python3
"""Render a MiniMax brush recipe from a pinned engine snapshot on macOS."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RELEASE_REF = "e5361ccc11da0238e7e566b99822341ccc9adeac"
SANDBOX = "/usr/bin/sandbox-exec"
MCODE = Path.home() / ".minimax-code/bin/mcode"
RENDER = """
from pathlib import Path
import sys
from engine.mypaint_canvas import MyPaintCanvas
canvas = MyPaintCanvas(width=int(sys.argv[1]), height=int(sys.argv[2]), grain=0.19)
try:
    result = canvas.run_paint_script(Path(sys.argv[4]).read_text())
    print(result, flush=True)
    output = Path(sys.argv[3])
    canvas.render(include_guides=False).save(output / "final.png")
    canvas.export_ora(output / "project.ora", layers_dir=output / "layers")
finally:
    canvas.close()
"""


def fingerprint(root):
    paths = [
        path for path in (root / "engine").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    ]
    paths.append(root / "brush_cli.py")
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def profile(writable, network):
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        '(allow file-write-data (literal "/dev/null"))',
    ]
    rules.extend(f"(allow file-write* (subpath {json.dumps(str(path))}))" for path in writable)
    rules.append('(deny network-outbound (remote ip "localhost:*"))' if network else "(deny network*)")
    return " ".join(rules)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def model_prompt(prompt, attachments, log_path, env, system_prompt=None):
    state = [(Path.home() / name).resolve() for name in (".minimax", ".minimax-code")]
    workspace = ROOT / "sessions/minimax"
    workspace.mkdir(parents=True, exist_ok=True)
    if workspace.resolve() != workspace:
        raise ValueError("MiniMax model workspace must not be a symlink")
    with tempfile.TemporaryDirectory(prefix=".model-run-", dir=workspace) as directory:
        scratch = Path(directory).resolve()
        response = scratch / "response.txt"
        command = [
            SANDBOX, "-p", profile([scratch, *state], True), str(MCODE), "exec",
            "--cwd", str(workspace), "--mode", "lightweight", "--permission", "off",
            "--timeout", "12m", "--output-last-message", str(response),
        ]
        for path in attachments:
            command.extend(["--file", str(path)])
        if system_prompt:
            command.extend(["--append-system-prompt", system_prompt])
        with log_path.open("w") as log:
            subprocess.run(command + ["--", prompt], cwd=scratch,
                           env={**env, "TMPDIR": str(scratch)}, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=750)
        fd = os.open(response, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("Expected a regular MiniMax response file")
            contents = handle.read(200_001)
        if len(contents) > 200_000:
            raise ValueError("MiniMax response exceeds the size limit")
        return contents


def code_block(contents):
    block = re.search(r"```(?:python|py|json)?\s*\n(.*?)```", contents, re.DOTALL)
    return block.group(1) if block else contents


def render(release, size, recipe, destination, env):
    with tempfile.TemporaryDirectory(prefix="export-", dir=env["TMPDIR"]) as staging:
        scratch = Path(staging)
        painted = scratch / "export"
        painted.mkdir()
        process = subprocess.run(
            [SANDBOX, "-p", profile([scratch], False), sys.executable, "-c", RENDER,
             *(str(value) for value in size), str(painted), str(recipe)],
            cwd=release, env={**env, "TMPDIR": staging}, text=True, capture_output=True, timeout=600,
        )
        if process.stderr:
            print(process.stderr, end="", file=sys.stderr, flush=True)
        process.check_returncode()
        if process.stdout:
            print(process.stdout, end="", flush=True)
        if painted.is_symlink() or any(path.is_symlink() for path in painted.rglob("*")):
            raise ValueError("Render outputs must not contain symlinks")
        painted.replace(destination)


def run(args):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.session):
        raise SystemExit("Invalid session name")
    if args.mode == "copy" and args.recipe:
        raise SystemExit("Copy jobs require the complete copy workflow. --recipe is for free mode.")
    from PIL import Image

    reference = args.reference.resolve(strict=True)
    with Image.open(reference) as image:
        width, height = image.size
    scale = 800 / max(width, height)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    sessions = ROOT / "sessions/minimax"
    sessions.mkdir(parents=True, exist_ok=True)
    if sessions.resolve() != sessions:
        raise SystemExit("MiniMax sessions path must not be a symlink")
    work = sessions / args.session
    intermediate = work / "intermediate"
    output = work / "final"
    if args.resume:
        if (args.mode == "free" and not args.recipe) or not output.is_dir() or any(output.iterdir()):
            raise SystemExit("Resume requires an existing session and an empty final directory. Free mode also requires --recipe.")
        session_paths = (work, intermediate, output, intermediate / "recipe.py", intermediate / "audit.json")
        if any(path.is_symlink() for path in session_paths):
            raise SystemExit("Session paths must not be symlinks")
    else:
        work.mkdir()
        intermediate.mkdir()
        output.mkdir()
    if args.mode == "free" and (intermediate / "copy").exists():
        raise SystemExit("Use --mode copy to resume a copy session")
    tmp = intermediate / "tmp"
    tmp.mkdir(exist_ok=args.resume)
    if tmp.is_symlink():
        raise SystemExit("Temporary directory must not be a symlink")
    env = {**os.environ, "TMPDIR": str(tmp), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    before = fingerprint(ROOT)
    revision = subprocess.check_output(["git", "rev-parse", RELEASE_REF], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory(prefix="brush-minimax-release-") as directory:
        release = Path(directory).resolve()
        archive = release / "release.tar"
        with archive.open("wb") as handle:
            subprocess.run(
                ["git", "archive", revision, "engine", "assets", "skills", "brush_cli.py"],
                cwd=ROOT, stdout=handle, check=True,
            )
        subprocess.run(["tar", "-xf", str(archive), "-C", str(release)], check=True)
        brew = Path(os.environ.get("BRUSH_HOMEBREW_PREFIX", "/opt/homebrew"))
        subprocess.run(
            ["cc", "-dynamiclib", "-O3", "engine/_mypaint_bridge.c",
             "-I" + str(brew / "opt/libmypaint/include/libmypaint"),
             "-I" + str(brew / "include"),
             "-I" + str(brew / "opt/glib/include/glib-2.0"),
             "-I" + str(brew / "opt/glib/lib/glib-2.0/include"),
             "-L" + str(brew / "opt/libmypaint/lib"), "-lmypaint",
             "-o", "engine/_mypaint_bridge.so"],
            cwd=release, check=True,
        )
        release_before = fingerprint(release)
        try:
            recipe = intermediate / "recipe.py"
            prompt = f"""You are the MiniMax artist in a collaborative painting workflow.
Study the attached reference and paint this brief: {args.brief}
Canvas has {width}x{height} pixels. Write the complete procedural Brush painting recipe as your final reply, in a single Python code block. Do not use shell tools. The runner will render your recipe.
Only use builtins range, len, float, int, abs, min, max, round, enumerate, zip, sum, list, dict, tuple and the preloaded math and seeded random objects. No imports, files, image tracing or direct pixel copying.
Create each layer with c.layer(name). Its return value is metadata. Pass the original layer name string to c.stroke. The stroke API is c.stroke(layer, brush_type, strokes, size_px=..., opacity=..., capture_every=500). Each stroke dict has points=[[x,y,pressure], ...], color=[r,g,b] and optional size_px/opacity. Coordinates are normalized. Valid brushes include 'oil_bristle', 'smudge_paint', 'dry_brush'. The background layer exists. Use layered, continuous curves for the major masses and directional, shorter strokes for texture. Follow the composition, palette and directional brushwork of the reference. Use several hundred to a few thousand varied paths through concise procedural loops. Fill the entire canvas. Deliver runnable Python with no explanations."""
            if args.mode == "copy":
                from copy_workflow import run_copy

                run_copy(
                    intermediate, output, reference, args.brief, revision, args.resume,
                    prompt, lambda task, files, log, system: model_prompt(task, files, log, env, system),
                    lambda source, destination: render(
                        release, (width, height), source, destination, env),
                )
            else:
                if args.recipe:
                    if args.recipe.resolve() != recipe.resolve():
                        shutil.copyfile(args.recipe, recipe)
                else:
                    ref_copy = intermediate / ("reference" + reference.suffix.lower())
                    shutil.copyfile(reference, ref_copy)
                    contents = model_prompt(prompt, [ref_copy], intermediate / "minimax.log", env)
                    (intermediate / "model-response.txt").write_text(contents)
                    recipe.write_text(code_block(contents))
                render(release, (width, height), recipe, output, env)
        finally:
            audit = {
                "engine_commit": revision,
                "workspace_engine_unchanged": fingerprint(ROOT) == before,
                "snapshot_engine_unchanged": fingerprint(release) == release_before,
            }
            (intermediate / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
            if not all([audit["workspace_engine_unchanged"], audit["snapshot_engine_unchanged"]]):
                raise RuntimeError("Engine files changed during painting")
    print(work / "final/final.png", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("reference", type=Path)
    parser.add_argument("brief")
    parser.add_argument("--mode", choices=("copy", "free"), default="copy")
    parser.add_argument("--recipe", type=Path, help="Render an existing recipe without calling MiniMax")
    parser.add_argument("--resume", action="store_true", help="Retry rendering in an existing session with an empty final directory")
    run(parser.parse_args())
