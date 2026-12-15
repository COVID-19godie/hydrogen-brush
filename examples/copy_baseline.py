"""COPY-001: Frozen zero-LLM baseline across parasol, skirt, and meadow regions."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_REGIONS = ("parasol", "skirt", "meadow")
DEFAULT_MODES = (
    ("single", ["--single-only"]),
    ("sequence", []),
    ("stop_control", ["--control"]),
)


def run_baseline(
    reference: Path,
    run_dir: Path,
    out_dir: Path,
    *,
    budget: int = 180,
    seed: int = 0,
    regions: tuple[str, ...] = DEFAULT_REGIONS,
) -> dict[str, object]:
    """Run frozen single-step, sequence, and control trials per region with zero LLM calls."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for region in regions:
        for mode_name, extra_flags in DEFAULT_MODES:
            sub_out = out_dir / f"{region}_{mode_name}"
            cmd = [
                sys.executable,
                "-m",
                "examples.oil_techniques",
                str(reference),
                str(run_dir),
                str(sub_out),
                "--region",
                region,
                "--budget",
                str(budget),
                "--seed",
                str(seed),
                *extra_flags,
            ]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            summary = json.loads(proc.stdout.strip().splitlines()[-1])
            report = json.loads((sub_out / "report.json").read_text(encoding="utf-8"))
            records.append(
                {
                    "region": region,
                    "mode": mode_name,
                    # Preserve the frozen benchmark vocabulary for historical comparisons.
                    "action": "stop" if summary["action"] == "review" else summary["action"],
                    "strokes": summary["strokes"],
                    "sequences": summary["sequences"],
                    "timings": report["timings"],
                    "before": report["before"],
                    "after": report["after"],
                    "inputs_sha256": report["inputs_sha256"],
                }
            )
    result = {
        "schema": "copy_baseline_v1",
        "budget": budget,
        "seed": seed,
        "regions": list(regions),
        "records": records,
    }
    (out_dir / "baseline_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--budget", type=int, default=180)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    res = run_baseline(args.reference, args.run, args.out, budget=args.budget, seed=args.seed)
    print(json.dumps({"regions": res["regions"], "runs": len(res["records"]), "out": str(args.out / "baseline_summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
