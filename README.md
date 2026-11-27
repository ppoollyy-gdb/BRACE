# BRACE: Budget-Aware Sparse Repair of Multivariate Time Series via Joint Cell Selection and Adjustment

BRACE repairs a multivariate time series under template-level RMS violation budgets. It jointly evaluates a candidate cell and its movement, readjusts selected cells, and carries unused per-template budget across windows.

## Install

The experiment scripts target Linux. From the repository root, using Python 3.10:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
```

## Prepare the datasets

Follow the [dataset guide](repair_design/dataset/README.md) to download the four source datasets and generate the experiment inputs.

## Run the experiments

For a quick check after preparing Exchange, use a 128-row prefix:

```bash
python -m repair_design.experiments.runners.run_repair repair_design/dataset/output/exchange_rate_all_mixed3_d0p05_s0 --k 0.2 --width 64 --row-limit 128 --output runs/smoke
```

For the main comparison, use the complete case with `K` in `{0, 0.2, 0.4}`. BRACE uses `W=256`. L1-SOCP and MISOCP use `B=64`. The commands below illustrate AEP at `K=0.2`.

```bash
aep=repair_design/dataset/output/AEP_all_mixed3_d0p05_s0
python -m repair_design.experiments.runners.run_repair "$aep" --k 0.2 --width 256 --output runs/aep-brace-k02
python -m repair_design.experiments.runners.run_repair "$aep" --method l1_socp --k 0.2 --width 64 --l1-merge --output runs/aep-l1-k02
python -m repair_design.experiments.runners.run_misocp aep --k 0.2 --output runs/aep-misocp-k02
```

Use a distinct output directory for each run. L1-SOCP uses independent batch budgets and Clarabel through CVXPY. MISOCP uses the SCIP big-M solver in `baselines/misocp_methods.py` and the stopping rules of the corresponding campaign. The runner saves a copy of the solver and its IPOPT options in each run directory. Its 6,000-minute algorithm-time limit applies to the whole case. Add `--plan-only` to the MISOCP command to validate the configuration before starting the solve. A timeout without a complete repair has no recovery metrics.

The runners also emit internal diagnostics. For full-series BRACE and L1-SOCP runs, `paper_metrics.json` reports edit count, movement, F1, TP and FP on the raw data scale. The evaluation thresholds are `abs(repaired - dirty) > 1e-6` for edits and `abs(dirty - clean) > 1e-9` for injected errors. Use the all-cell MAE for comparison to the paper.

For AEP window sensitivity, vary `--width` over `16 32 64 100 256 512` at `K=0.2`. For AEP tolerance sensitivity, vary `--k` over `0 0.2 0.4 0.6 0.8` with width 256 for BRACE and width 64 for the solver baselines. To run the selected AEP ablation:

```bash
python -m repair_design.experiments.runners.module_ablation --results-dir runs/ablation --workers 1 --variants Full wo_joint_selection wo_readjustment wo_budget_carryover
```

## Reported results

The `results/` directory contains the data used in the paper tables:

| File | Contents |
|---|---|
| `main_comparison.csv` | Main comparison for the four datasets, including runtime, edits and movement |
| `table2_extended_metrics.csv` | Recovery table with original errors, pre-repair MAE, TP and FP |
| `aep_sensitivity.csv` | AEP tolerance and window-size settings reported in the paper. For the window-size sweep, the fixed baseline references at K=0.2 are in the tolerance rows. |
| `aep_ablation.csv` | Four settings in the selected AEP ablation |

The [MTSClean-hard baseline code](repair_design/experiments/baselines/mtsclean_hard) is included in this repository. It implements the [paper's local LP method](https://www.vldb.org/pvldb/vol17/p4840-wang.pdf), with optional pointwise K relaxation and `--skip` handling that preserves observed values for locally infeasible rows.