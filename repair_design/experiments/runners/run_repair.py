"""Run one BRACE or L1-SOCP experiment on an exported case."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np

from repair_design.experiments.analysis import raw_movement
from repair_design.experiments.runners import portable_baseline_runs as runs
from repair_design.experiments.runners import v4_campaign as v4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="directory containing clean.csv, dirty.csv and constraints.json")
    parser.add_argument("--method", choices=("brace", "l1_socp"), default="brace")
    parser.add_argument("--k", type=float, required=True)
    parser.add_argument("--width", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--row-limit", type=int, help="use a prefix for a quick validation")
    parser.add_argument("--l1-merge", action="store_true", help="enable two-window recovery for L1-SOCP")
    args = parser.parse_args()
    brace = args.method == "brace"
    method = "ours_carry" if brace else "l1_socp"
    width = args.width if args.width is not None else (256 if brace else 64)
    if width <= 0 or args.k < 0 or (args.row_limit is not None and args.row_limit <= 0):
        parser.error("width and row limit must be positive, and K must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    name = "case"
    runs.DEFAULT_CASES[name] = args.case.resolve()
    with (v4.use_v4() if brace else nullcontext()):
        result = runs.run_one(
            name, method, args.k, width, args.output.resolve(),
            resume=False, merge_previous_window=brace or args.l1_merge,
            metric_protocol=runs.VISIBLE_METRICS, row_limit=args.row_limit,
            greedy_variant="priority_fast" if brace else "baseline",
        )
    if result.get("status") != "complete" or not result.get("feasible"):
        raise SystemExit(f"Repair did not complete: {result.get('status')}")
    folder = args.output / f"{name}_{method}_K{args.k:g}_B{width}"
    if args.row_limit is None:
        case = runs._load_case(args.case.resolve())
        normalization = case["normalization"]
        raw_scale = np.asarray(normalization["scale"])
        objective_scale = raw_scale * np.asarray(normalization["movement_scale_in_standardized_space"])
        metrics = raw_movement.calculate(
            folder, case["dirty_path"], raw_scale, objective_scale, case["clean_path"],
        )
        metrics["post_repair_mae"] = result.get("mae_all_cells")
        metrics["edited_cells"] = metrics["cell_changes_raw"]
        (folder / "paper_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Repair complete. See {folder / 'summary.json'}")


if __name__ == "__main__":
    main()
