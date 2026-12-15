"""Checkpointed workflow for the local MiniMax copy runner."""

import ast
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageFilter

if __package__:
    from .minimax_paint import code_block, digest
else:
    from minimax_paint import code_block, digest

PROMPT = Path(__file__).with_name("copy_prompt.md")
COPY_REFINEMENTS_PER_RUN = 3
REVIEW_FIELDS = ("composition", "values_and_color", "stroke_direction", "edge_coverage")


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def write_text(path, contents):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(contents)
    temp.replace(path)


def validate_recipe(recipe):
    """Reject assignments that replace globals provided by the paint engine."""
    reserved = {"c", "math", "random"}
    for node in ast.walk(ast.parse(recipe.read_text(), filename=str(recipe))):
        names = ()
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names = (node.id,)
        elif isinstance(node, ast.arg):
            names = (node.arg,)
        elif isinstance(node, ast.alias):
            names = (node.asname or node.name.split(".")[0],)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                               ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            names = (node.name,)
        elif isinstance(node, ast.MatchMapping):
            names = (node.rest,)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names = node.names
        for name in names:
            if name in reserved:
                raise ValueError(f"Line {node.lineno}: {name!r} is reserved by the Brush canvas API. Rename that binding.")


RECIPE_RULE = (
    "The runner provides c, math and random. Never bind or delete these names, "
    "including loop counters, function parameters and local variables."
)


def file_hashes(directory):
    return {
        str(path.relative_to(directory)): digest(path)
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def render_draft(stage, task, attachments, ask, render, log_prefix, system, recipe_prompt):
    recipe = stage / "recipe.py"
    rendered = stage / "render"
    checkpoint = stage / "draft.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved["recipe_sha256"] != digest(recipe) or saved["render"] != file_hashes(rendered):
            raise ValueError(f"Unreviewed render changed: {stage.name}")
        return

    if not recipe.exists():
        write_text(recipe, code_block(ask(task, attachments, log_prefix.with_suffix(".log"), system)))

    # The renderer commits the whole export directory atomically. A process
    # interruption before the receipt is written can still reuse that export.
    if not rendered.exists():
        def draw():
            validate_recipe(recipe)
            render(recipe, rendered)

        failure_record = stage / "failure.json"
        try:
            if failure_record.exists():
                saved = json.loads(failure_record.read_text())
                if saved["recipe_sha256"] == digest(recipe):
                    raise ValueError(saved["error"])
            draw()
        except (SyntaxError, ValueError, subprocess.CalledProcessError) as error:
            failure = (getattr(error, "stderr", None) or str(error))[-5000:]
            write_json(failure_record, {"recipe_sha256": digest(recipe), "error": failure})
            write_text(stage / "failed.py", recipe.read_text())
            repair = (
                f"{recipe_prompt}\n{RECIPE_RULE}\n"
                "REPAIR EXECUTION: fix the error below and preserve the planned painting. "
                f"Return a complete replacement recipe.\n{failure}\nRecipe:\n{recipe.read_text()}"
            )
            repaired = ask(repair, attachments, log_prefix.with_name(log_prefix.name + "-repair.log"), system)
            write_text(recipe, code_block(repaired))
            try:
                draw()
            except (SyntaxError, ValueError, subprocess.CalledProcessError) as retry_error:
                failure = (getattr(retry_error, "stderr", None) or str(retry_error))[-5000:]
                write_json(failure_record, {"recipe_sha256": digest(recipe), "error": failure})
                raise
    if not all((rendered / name).is_file() for name in ("final.png", "project.ora")):
        raise ValueError(f"Incomplete draft export: {stage.name}")
    write_json(checkpoint, {"recipe_sha256": digest(recipe), "render": file_hashes(rendered)})


def read_review(contents):
    visual = json.loads(code_block(contents))
    if not isinstance(visual, dict) or any(type(visual.get(key)) is not bool for key in REVIEW_FIELDS):
        raise ValueError("Copy review must return a boolean for every criterion")
    if not isinstance(visual.get("repair"), str) or not visual["repair"].strip():
        raise ValueError("Copy review must include findings")
    return visual


def reference_field(path):
    with Image.open(path) as source:
        image = source.convert("RGB").resize((192, 192)).filter(ImageFilter.GaussianBlur(1))
    rgb = np.asarray(image, dtype=float)
    dy, dx = np.gradient(rgb @ [0.2126, 0.7152, 0.0722])
    tiles = []
    for y in range(0, 192, 24):
        for x in range(0, 192, 24):
            region = np.s_[y:y + 24, x:x + 24]
            gx, gy = dx[region], dy[region]
            xx, yy, xy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
            angle = np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) + 90
            coherence = np.hypot(xx - yy, 2 * xy) / max(xx + yy, 1e-9)
            tiles.append({
                "center": [(x + 12) / 192, (y + 12) / 192],
                "rgb": rgb[region].mean(axis=(0, 1)).round().astype(int).tolist(),
                "direction_deg": round(float(angle)),
                "coherence": round(float(coherence), 2),
            })
    return tiles


def edge_mismatch(reference, preview):
    # Conservative check for bright unpainted-looking borders over dark source areas.
    images = []
    for path in (reference, preview):
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("L").resize((192, 192))))
    source, painted = images
    edges = np.ones((192, 192), dtype=bool)
    edges[10:-10, 10:-10] = False
    return round(float(np.mean((source[edges] < 165) & (painted[edges] > 230))), 4)


def check_stage(stage, inputs):
    receipt = json.loads((stage / "review.json").read_text())
    if receipt["inputs"] != inputs or any(
        digest(stage / relative) != checksum for relative, checksum in receipt["files"].items()
    ):
        raise ValueError(f"Copy checkpoint changed: {stage.name}")
    return receipt


def run_copy(intermediate, output, reference, brief, revision, resume, recipe_prompt, ask, render):
    state = intermediate / "copy"
    state.mkdir(exist_ok=resume)
    if state.is_symlink():
        raise ValueError("Copy checkpoint directory must not be a symlink")
    with (state / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(output.iterdir()):
            raise ValueError("Copy output already exists")
        _run_locked(state, output, reference, brief, revision, recipe_prompt, ask, render)


def _run_locked(state, output, reference, brief, revision, recipe_prompt, ask, render):
    system = PROMPT.read_text()
    pinned_ref = state / "reference.png"
    manifest = state / "job.json"
    inputs = {
        "version": 1,
        "reference_sha256": digest(reference),
        "system_prompt_sha256": digest(PROMPT),
        "engine_commit": revision,
        "brief": brief,
    }
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["inputs"] != inputs or saved["reference_png_sha256"] != digest(pinned_ref):
            raise ValueError("Copy inputs have changed. Start a new session for different inputs.")
        field = saved["reference_field"]
    else:
        with Image.open(reference) as source:
            source.convert("RGB").save(pinned_ref)
        field = reference_field(pinned_ref)
        write_json(manifest, {
            "inputs": inputs, "reference_png_sha256": digest(pinned_ref), "reference_field": field,
        })

    previous = None
    previous_review = None
    stages = sorted(path for path in state.glob("pass-*") if path.is_dir())
    for stage in stages:
        previous_review = check_stage(stage, inputs)
        previous = stage

    # Run feedback cycles automatically, with a bounded model-call budget.
    stop = max(1, len(stages)) + COPY_REFINEMENTS_PER_RUN
    for stage_number in range(len(stages), stop):
        if previous_review and previous_review["approved"]:
            break
        stage_name = f"pass-{stage_number:03d}"
        attachments = [pinned_ref]
        context = "BLOCK-IN: reproduce major shapes and values. Fill the canvas before detail."
        if previous:
            attachments.append(previous / "render/final.png")
            context = (
                "REFINE: repair the recorded defects using both attached images. "
                "Follow local contours and avoid evenly spaced texture.\n"
                f"Review: {json.dumps(previous_review['visual'], ensure_ascii=False)}\n"
                f"Measured bright-edge mismatch: {previous_review['bright_edge_mismatch']}\n"
                f"Previous recipe:\n{(previous / 'recipe.py').read_text()}"
            )
        pending = state / "pending"
        pending.mkdir(exist_ok=True)
        stage = pending / stage_name
        stage.mkdir(exist_ok=True)
        basis = {
            "inputs": inputs,
            "previous_review_sha256": digest(previous / "review.json") if previous else None,
        }
        stage_basis = stage / "basis.json"
        if stage_basis.exists() and json.loads(stage_basis.read_text()) != basis:
            raise ValueError(f"Draft inputs changed: {stage_name}")
        if not stage_basis.exists():
            write_json(stage_basis, basis)
        task = f"{recipe_prompt}\n{RECIPE_RULE}\n{context}\nReference color/direction tiles: {json.dumps(field)}"
        render_draft(stage, task, attachments, ask, render, state / f"{stage_name}-paint", system, recipe_prompt)
        rendered = stage / "render"
        preview = rendered / "final.png"
        edge = edge_mismatch(pinned_ref, preview)
        review_task = (
            f"REVIEW the second image against the first for this brief: {brief}. "
            f"Measured bright-edge mismatch: {edge:.1%}. "
            f"Return only JSON with boolean keys {', '.join(REVIEW_FIELDS)} "
            "and a nonempty string key repair giving concrete findings and fixes."
        )
        review_response = stage / "review-response.txt"
        review_images = [pinned_ref, preview]
        if not review_response.exists():
            write_text(review_response, ask(
                review_task, review_images, state / f"{stage_name}-review.log", system,
            ))
        try:
            visual = read_review(review_response.read_text())
        except ValueError as error:
            write_text(review_response, ask(
                f"{review_task}\nThe last review response was invalid: {error}. Reissue the review as JSON.",
                review_images, state / f"{stage_name}-review-repair.log", system,
            ))
            visual = read_review(review_response.read_text())
        previous_review = {
            "inputs": inputs,
            "visual": visual,
            "bright_edge_mismatch": edge,
            "approved": stage_number > 0 and edge <= 0.08 and all(visual[key] for key in REVIEW_FIELDS),
            "files": {name: checksum for name, checksum in file_hashes(stage).items()
                      if name != "review.json"},
        }
        write_json(stage / "review.json", previous_review)
        previous = state / stage_name
        stage.replace(previous)

    if not previous_review or not previous_review["approved"]:
        raise SystemExit(f"Copy needs revision. Resume this session. Latest review: {previous / 'review.json'}")
    check_stage(previous, inputs)
    with tempfile.TemporaryDirectory(prefix="publish-", dir=state) as directory:
        publish = Path(directory) / "final"
        shutil.copytree(previous / "render", publish)
        publish.replace(output)
