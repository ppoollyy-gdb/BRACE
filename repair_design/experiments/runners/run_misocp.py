"""Run a main-table B=64 MISOCP case using its archived solver."""

import argparse
from pathlib import Path
import shutil

from repair_design.experiments.runners import k04_campaign, limited_misocp_campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("swat", "aep", "exchange_rate", "psm"))
    parser.add_argument("--k", type=float, required=True, choices=(0.0, 0.2, 0.4, 0.6, 0.8))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true", help="validate the configuration without solving")
    args = parser.parse_args()

    sensitivity = args.k > 0.4
    if sensitivity and args.dataset != "aep":
        parser.error("K=0.6 and K=0.8 are AEP sensitivity settings")
    campaign = k04_campaign if args.k >= 0.4 else limited_misocp_campaign
    shared = limited_misocp_campaign.shared
    case = shared.CASES[args.dataset]
    required = ("clean.csv", "dirty.csv", "constraints.json")
    for name in required:
        if not (case / name).is_file():
            parser.error(f"missing {case / name}; follow the dataset preparation instructions")
    shared.CASES = {args.dataset: case}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    baselines = Path(__file__).resolve().parents[1] / "baselines"
    for source_name, output_name in (
        ("misocp_methods.py", "solver.py"),
        ("ipopt_amd.opt", "ipopt_amd.opt"),
    ):
        source, destination = baselines / source_name, out / output_name
        if destination.exists():
            if source.read_bytes() != destination.read_bytes():
                parser.error(f"{destination} differs from the archived version; choose a fresh directory")
        else:
            shutil.copyfile(source, destination)

    plan = campaign.plan_for(out)
    if sensitivity and not plan.get("include_ablation"):
        plan["include_ablation"] = True
        plan["tasks"] = campaign.tasks(include_ablation=True)
        shared.save(out / "plan.json", plan)
    task_name = f"{args.dataset}_misocp_K{args.k:g}_B64"
    task = next((item for item in plan["tasks"] if item["id"] == task_name), None)
    if task is None:
        parser.error(f"case {task_name} is not in this result directory's plan")
    campaign.verify(out, plan)
    if args.plan_only:
        print(f"Validated {task_name}. See {out / 'plan.json'}")
        return
    if campaign is limited_misocp_campaign:
        campaign.worker(out, task, enforce_limits=True)
    else:
        campaign.worker(out, task)
    print(f"Recorded result: {out / 'full' / task_name / 'summary.json'}")


if __name__ == "__main__":
    main()
