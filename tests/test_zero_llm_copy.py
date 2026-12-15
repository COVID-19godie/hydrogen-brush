import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from examples.zero_llm_copy import run_zero_llm_copy


def _make_reference(path: Path, width: int = 128, height: int = 96) -> Path:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:48, :] = (90, 140, 200)
    arr[48:, :] = (70, 120, 60)
    arr[20:76, 36:92] = (210, 160, 75)
    arr[32:64, 52:76] = (240, 215, 140)
    Image.fromarray(arr).save(path)
    return path


def test_zero_llm_copy_produces_all_artifacts_and_improves_canvas(tmp_path: Path):
    ref = _make_reference(tmp_path / "ref.png")
    out_dir = tmp_path / "copy_out"
    report = run_zero_llm_copy(ref, out_dir, max_dim=128, budget=90, seed=7)

    assert report["llm_requests"] == 0
    assert report["elapsed_sec"] > 0
    assert report["total_drawn"] > 0
    assert report["after"]["rgb_mae"] < report["before"]["rgb_mae"]

    final_png = Path(report["artifacts"]["final_png"])
    project_ora = Path(report["artifacts"]["project_ora"])
    trace_json = Path(report["artifacts"]["trace_json"])
    assert final_png.is_file()
    assert project_ora.is_file() and zipfile.is_zipfile(project_ora)
    assert trace_json.is_file()

    trace = json.loads(trace_json.read_text(encoding="utf-8"))
    assert trace["llm_requests"] == 0
    assert trace["total_drawn"] == report["total_drawn"]
    assert len(trace["events"]) >= 1


def test_zero_llm_copy_cli(tmp_path: Path):
    ref = _make_reference(tmp_path / "ref.png")
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "examples.zero_llm_copy", str(ref), str(out_dir), "--max-dim", "96", "--budget", "45"],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["llm_requests"] == 0
    assert (out_dir / "final.png").is_file()
    assert (out_dir / "project.ora").is_file()
    assert (out_dir / "trace.json").is_file()
