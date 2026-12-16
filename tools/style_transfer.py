#!/usr/bin/env python3
"""Standalone CLI for hierarchical physical-brush JSON style transfer and 6-image benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.style_spec import apply_style_ref_to_spec, load_style_spec
from engine.style_transfer import replay_strokes_json, stylize_image_to_strokes

DEFAULT_PRESETS = ("impressionist_oil", "cel_anime")
PHASE_D_SCHOOLS = (
    "monet_impressionist",
    "vangogh_expressive",
    "sargent_alla_prima",
    "cezanne_constructive",
    "classical_glazing",
)
PHASE_D_SUBJECT_MATRIX: dict[str, dict[str, str]] = {
    "01_jobs_portrait": {
        "monet_impressionist": "stress_test",
        "vangogh_expressive": "primary",
        "sargent_alla_prima": "primary",
        "cezanne_constructive": "supported",
        "classical_glazing": "primary",
    },
    "02_city_street": {
        "monet_impressionist": "primary",
        "vangogh_expressive": "supported",
        "sargent_alla_prima": "supported",
        "cezanne_constructive": "supported",
        "classical_glazing": "stress_test",
    },
    "03_indoor_arch": {
        "monet_impressionist": "primary",
        "vangogh_expressive": "primary",
        "sargent_alla_prima": "primary",
        "cezanne_constructive": "primary",
        "classical_glazing": "supported",
    },
    "04_forest": {
        "monet_impressionist": "primary",
        "vangogh_expressive": "primary",
        "sargent_alla_prima": "supported",
        "cezanne_constructive": "primary",
        "classical_glazing": "supported",
    },
    "05_night_scene": {
        "monet_impressionist": "stress_test",
        "vangogh_expressive": "primary",
        "sargent_alla_prima": "stress_test",
        "cezanne_constructive": "stress_test",
        "classical_glazing": "stress_test",
    },
    "06_fabric": {
        "monet_impressionist": "supported",
        "vangogh_expressive": "supported",
        "sargent_alla_prima": "supported",
        "cezanne_constructive": "primary",
        "classical_glazing": "primary",
    },
}
BENCHMARK_PHOTOS = (
    "01_jobs_portrait.jpg",
    "02_city_street.jpg",
    "03_indoor_arch.jpg",
    "04_forest.jpg",
    "05_night_scene.jpg",
    "06_fabric.jpg",
)
DEFAULT_STYLE_REFS = (
    ("matisse_boats", "193300011_bemberg_foundation_henri_matisse_boats_i.jpg"),
)


def _read_rgb(path: Path, max_dim: int = 512) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if max_dim > 0 and max(h, w) > max_dim:
        scale = float(max_dim) / float(max(h, w))
        nh = max(32, int(round(h * scale)))
        nw = max(32, int(round(w * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return rgb


def _write_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _make_labeled_strip(tiles: list[tuple[str, np.ndarray]], tile_h: int = 240) -> np.ndarray:
    rendered_tiles: list[np.ndarray] = []
    for label, img in tiles:
        h, w = img.shape[:2]
        tw = max(64, int(round(w * (tile_h / max(1, h)))))
        resized = cv2.resize(img, (tw, tile_h), interpolation=cv2.INTER_AREA)
        bar = np.full((28, tw, 3), 24, dtype=np.uint8)
        cv2.putText(bar, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        rendered_tiles.append(np.vstack([bar, resized]))
    return np.hstack(rendered_tiles)


def run_single(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    content_rgb = _read_rgb(in_path, max_dim=args.max_dim)
    spec = load_style_spec(args.style)
    style_ref_rgb = _read_rgb(Path(args.style_ref), max_dim=384) if args.style_ref else None
    if style_ref_rgb is not None:
        spec = apply_style_ref_to_spec(spec, style_ref_rgb)

    strokes_doc, stylized_rgb, report = stylize_image_to_strokes(
        content_rgb, spec, style_ref_rgb=style_ref_rgb
    )
    report.pop("_stage_previews", None)

    replayed_rgb = replay_strokes_json(strokes_doc)
    roundtrip_mae = float(np.mean(np.abs(stylized_rgb.astype(np.float32) - replayed_rgb.astype(np.float32))))
    report["engineering"]["roundtrip_replay_mae"] = round(roundtrip_mae, 4)

    stem = in_path.stem
    (out_dir / f"{stem}_{spec['name']}.strokes.json").write_text(
        json.dumps(strokes_doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )
    _write_rgb(out_dir / f"{stem}_{spec['name']}.png", stylized_rgb)
    (out_dir / f"{stem}_{spec['name']}_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def run_replay(args: argparse.Namespace) -> int:
    doc = json.loads(Path(args.strokes_json).read_text(encoding="utf-8"))
    rgb = replay_strokes_json(doc)
    _write_rgb(Path(args.out), rgb)
    print(f"Replayed {len(doc.get('ops', []))} strokes -> {args.out}")
    return 0


def run_benchmark(args: argparse.Namespace) -> int:
    photos_dir = ROOT_DIR / "references" / "real_photos"
    oil_dir = ROOT_DIR / "references" / "open_oil"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    strips: list[np.ndarray] = []

    for fname in BENCHMARK_PHOTOS:
        p = photos_dir / fname
        if not p.exists():
            continue
        stem = p.stem
        content_rgb = _read_rgb(p, max_dim=args.max_dim)
        tiles: list[tuple[str, np.ndarray]] = [("original", content_rgb)]
        img_dir = out_dir / stem
        img_dir.mkdir(parents=True, exist_ok=True)

        for preset in DEFAULT_PRESETS:
            spec = load_style_spec(preset)
            strokes_doc, out_rgb, report = stylize_image_to_strokes(content_rgb, spec)
            previews = report.pop("_stage_previews", {})

            strokes_path = img_dir / f"{preset}.strokes.json"
            strokes_path.write_text(json.dumps(strokes_doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
            replayed = replay_strokes_json(json.loads(strokes_path.read_text(encoding="utf-8")))
            roundtrip_mae = float(np.mean(np.abs(out_rgb.astype(np.float32) - replayed.astype(np.float32))))
            report["engineering"]["roundtrip_replay_mae"] = round(roundtrip_mae, 4)

            _write_rgb(img_dir / f"{preset}.png", out_rgb)
            if preset == "impressionist_oil" and "underpaint" in previews:
                tiles.append(("oil:underpaint", previews["underpaint"]))
            tiles.append((preset, out_rgb))
            summary_rows.append({"image": stem, "variant": preset, **report})

        for ref_tag, ref_fname in DEFAULT_STYLE_REFS:
            ref_path = oil_dir / ref_fname
            if not ref_path.exists():
                continue
            ref_rgb = _read_rgb(ref_path, max_dim=384)
            base_spec = load_style_spec("impressionist_oil")
            base_spec["name"] = f"oil_{ref_tag}"
            strokes_doc, out_rgb, report = stylize_image_to_strokes(
                content_rgb, base_spec, style_ref_rgb=ref_rgb
            )
            report.pop("_stage_previews", None)
            strokes_path = img_dir / f"ref_{ref_tag}.strokes.json"
            strokes_path.write_text(json.dumps(strokes_doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
            replayed = replay_strokes_json(json.loads(strokes_path.read_text(encoding="utf-8")))
            report["engineering"]["roundtrip_replay_mae"] = round(
                float(np.mean(np.abs(out_rgb.astype(np.float32) - replayed.astype(np.float32)))), 4
            )
            _write_rgb(img_dir / f"ref_{ref_tag}.png", out_rgb)
            tiles.append((f"ref:{ref_tag}", out_rgb))
            summary_rows.append({"image": stem, "variant": f"ref_{ref_tag}", **report})

        strip = _make_labeled_strip(tiles, tile_h=240)
        _write_rgb(img_dir / "comparison_strip.png", strip)
        strips.append(strip)

    if strips:
        max_w = max(s.shape[1] for s in strips)
        padded = []
        for s in strips:
            if s.shape[1] < max_w:
                pad = np.full((s.shape[0], max_w - s.shape[1], 3), 24, dtype=np.uint8)
                s = np.hstack([s, pad])
            padded.append(s)
        _write_rgb(out_dir / "benchmark_grid.png", np.vstack(padded))

    (out_dir / "benchmark_report.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Benchmark completed: {len(summary_rows)} runs written to {out_dir}")
    return 0


def run_phase_d(args: argparse.Namespace) -> int:
    """Generate locked 6-image x 5-school anonymized Phase D blind-evaluation dataset."""
    import subprocess

    photos_dir = ROOT_DIR / "references" / "real_photos"
    out_dir = Path(args.out_dir)
    for sub_d in ("anonymous", "originals", "internal/strokes", "internal/previews", "internal/engineering", "reviews", "grids"):
        (out_dir / sub_d).mkdir(parents=True, exist_ok=True)

    git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR, text=True).strip()
    entries: list[dict[str, Any]] = []
    for fname in BENCHMARK_PHOTOS:
        p = photos_dir / fname
        if not p.exists():
            continue
        stem = p.stem
        content_rgb = _read_rgb(p, max_dim=args.max_dim)
        _write_rgb(out_dir / "originals" / f"{stem}.png", content_rgb)

        for school in PHASE_D_SCHOOLS:
            spec = load_style_spec(school)
            doc, out_rgb, report = stylize_image_to_strokes(content_rgb, spec)
            previews = report.pop("_stage_previews", {})

            strokes_path = out_dir / "internal" / "strokes" / f"{stem}__{school}.strokes.json"
            strokes_path.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
            replayed_rgb = replay_strokes_json(json.loads(strokes_path.read_text(encoding="utf-8")))
            rt_mae = round(float(np.mean(np.abs(out_rgb.astype(np.float32) - replayed_rgb.astype(np.float32)))), 4)
            report["engineering"]["roundtrip_replay_mae"] = rt_mae

            for pk, pv in previews.items():
                _write_rgb(out_dir / "internal" / "previews" / f"{stem}__{school}__{pk}.png", pv)

            eng_path = out_dir / "internal" / "engineering" / f"{stem}__{school}.json"
            eng_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            tier = PHASE_D_SUBJECT_MATRIX.get(stem, {}).get(school, "supported")
            entries.append({
                "image": stem,
                "school": school,
                "suitability_tier": tier,
                "rgb": replayed_rgb,
                "roundtrip_replay_mae": rt_mae,
                "live_replay_mae": report["engineering"]["live_replay_mae"],
            })

    rng = np.random.default_rng(42)
    order = rng.permutation(len(entries))
    answer_key: dict[str, Any] = {}
    anon_tiles: list[tuple[str, np.ndarray]] = []
    for idx, orig_idx in enumerate(order, start=1):
        pid = f"P{idx:03d}"
        item = entries[int(orig_idx)]
        _write_rgb(out_dir / "anonymous" / f"{pid}.png", item["rgb"])
        anon_tiles.append((pid, item["rgb"]))
        answer_key[pid] = {
            "image": item["image"],
            "school": item["school"],
            "suitability_tier": item["suitability_tier"],
            "live_replay_mae": item["live_replay_mae"],
            "roundtrip_replay_mae": item["roundtrip_replay_mae"],
        }

    # Build anonymous 5-column contact sheet
    rows_grid: list[np.ndarray] = []
    for i in range(0, len(anon_tiles), 5):
        strip = _make_labeled_strip(anon_tiles[i : i + 5], tile_h=220)
        rows_grid.append(strip)
    if rows_grid:
        max_w = max(r.shape[1] for r in rows_grid)
        padded = [
            np.hstack([r, np.full((r.shape[0], max_w - r.shape[1], 3), 24, dtype=np.uint8)]) if r.shape[1] < max_w else r
            for r in rows_grid
        ]
        _write_rgb(out_dir / "grids" / "anonymous_grid.png", np.vstack(padded))

    (out_dir / "internal" / "answer_key.json").write_text(
        json.dumps(answer_key, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "git_commit": git_commit,
        "max_dim": int(args.max_dim),
        "seed": 42,
        "photos": list(BENCHMARK_PHOTOS),
        "schools": list(PHASE_D_SCHOOLS),
        "subject_matrix": PHASE_D_SUBJECT_MATRIX,
        "total_works": len(entries),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase D1 dataset generated: {len(entries)} anonymized works in {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="JSON-driven physical-brush style transfer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run style transfer on a single image")
    p_run.add_argument("--input", required=True, help="Path to content image")
    p_run.add_argument("--style", required=True, help="Preset name or path to style_spec.json")
    p_run.add_argument("--style-ref", default=None, help="Optional style reference image")
    p_run.add_argument("--out-dir", default="reports/json_style_transfer/single", help="Output directory")
    p_run.add_argument("--max-dim", type=int, default=512, help="Max image dimension")

    p_rep = sub.add_parser("replay", help="Replay a saved strokes.json onto MyPaintCanvas")
    p_rep.add_argument("--strokes-json", required=True, help="Path to strokes.json")
    p_rep.add_argument("--out", required=True, help="Output PNG path")

    p_bench = sub.add_parser("benchmark", help="Run 6-image benchmark (oil + cel + style_ref)")
    p_bench.add_argument("--out-dir", default="reports/json_style_transfer/benchmark_v2", help="Output directory")
    p_bench.add_argument("--max-dim", type=int, default=448, help="Max image dimension")

    p_pd = sub.add_parser("phase-d", help="Generate 6-image x 5-school anonymized Phase D blind-eval dataset")
    p_pd.add_argument("--out-dir", default="reports/json_style_transfer/phase_d_v1", help="Output directory")
    p_pd.add_argument("--max-dim", type=int, default=448, help="Max image dimension")

    args = parser.parse_args()
    if args.cmd == "run":
        return run_single(args)
    if args.cmd == "replay":
        return run_replay(args)
    if args.cmd == "phase-d":
        return run_phase_d(args)
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
