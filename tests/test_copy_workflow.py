import json
import subprocess

from PIL import Image
import pytest

from tools.copy_workflow import REVIEW_FIELDS, run_copy, validate_recipe


@pytest.mark.parametrize("source", [
    "c = 1",
    "for c in range(2): pass",
    "def draw(c): pass",
    "def random(): pass",
    "del math",
])
def test_recipe_cannot_rebind_canvas_globals(tmp_path, source):
    recipe = tmp_path / "recipe.py"
    recipe.write_text(source)
    with pytest.raises(ValueError, match="reserved"):
        validate_recipe(recipe)


def test_copy_repairs_preserves_preview_and_auto_refines(tmp_path):
    reference = tmp_path / "reference.png"
    Image.new("RGB", (32, 32), "#193550").save(reference)
    output = tmp_path / "final"
    output.mkdir()
    intermediate = tmp_path / "intermediate"
    intermediate.mkdir()
    events = []
    reviews = 0

    def ask(task, attachments, log, system):
        nonlocal reviews
        assert "COPY job" in system
        if task.startswith("REVIEW"):
            reviews += 1
            events.append("review")
            if reviews == 1:
                raise ConnectionError("interrupted review")
            if reviews == 3:
                return "malformed review"
            return json.dumps({
                **dict.fromkeys(REVIEW_FIELDS, reviews >= 5),
                "repair": "Compare the contours with the reference.",
            })
        if "REPAIR EXECUTION" in task:
            events.append("repair")
            assert "reserved" in task
            return 'c.layer("test")'
        events.append("paint")
        return "c = 1" if events == ["paint"] else 'c.layer("test")'

    def render(recipe, target):
        events.append("render")
        assert recipe.read_text() == 'c.layer("test")'
        target.mkdir()
        (target / "final.png").write_bytes(reference.read_bytes())
        (target / "project.ora").write_bytes(b"fixture")

    def run(resume):
        run_copy(intermediate, output, reference, "Copy", "release", resume, "Brush API", ask, render)

    with pytest.raises(ConnectionError, match="interrupted review"):
        run(False)
    assert events == ["paint", "repair", "render", "review"]
    assert (intermediate / "copy/pending/pass-000/render/final.png").is_file()
    assert not list(output.iterdir())

    run(True)
    assert events == [
        "paint", "repair", "render", "review", "review",
        "paint", "render", "review", "review",
        "paint", "render", "review",
    ]
    assert (output / "final.png").is_file()
    assert all((intermediate / f"copy/pass-{idx:03d}/review.json").is_file() for idx in range(3))


def test_copy_render_failure_is_sent_back_to_painter(tmp_path):
    from tools.copy_workflow import render_draft

    calls = []

    def ask(task, attachments, log, system):
        if calls:
            assert "engine trace" in task
        calls.append(task)
        return 'c.layer("test")'

    def render(recipe, target):
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, ["renderer"], stderr="engine trace")
        target.mkdir()
        for name in ("final.png", "project.ora"):
            (target / name).write_text("fixture")

    render_draft(tmp_path, "paint", [], ask, render, tmp_path / "paint", "COPY", "API")
    assert len(calls) == 2
    assert (tmp_path / "draft.json").is_file()
