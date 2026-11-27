# Prepare the datasets

Download the source files and place them at the paths below, relative to `repair_design/dataset/input/`.

| Dataset | Source | Local path | Experimental shape |
|---|---|---|---|
| SWaT | [iTrust SWaT](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/) | `SWAT/SWaT_Dataset_Normal_v1.xlsx` | 495,000 × 51 |
| AEP | [UCI Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) | `AEP/energydata_complete.csv` | 19,735 × 28 |
| Exchange | [Original exchange rate data](https://github.com/laiguokun/multivariate-time-series-data/blob/master/exchange_rate/exchange_rate.txt.gz) | `exchange_rate/exchange_rate.txt` (decompress first) | 7,588 × 8 |
| PSM | [eBay RANSynCoders](https://github.com/eBay/RANSynCoders/tree/master/data) | `PSM/train.csv` | 132,481 × 25 |

The SWaT file is the normal-operation Version 1 recording. Use the PSM training split and exclude its timestamp column. The PSM command allows interpolation of internal gaps up to 1,573 rows, matching the benchmark configuration.

Run the following from the repository root. The exporter prepares `clean.csv`, `dirty.csv`, and `constraints.json`. The full-series case constructor calibrates constraint bounds on the clean reference and applies mixed synthetic corruption with density 0.05 and seed 0.

```bash
input=repair_design/dataset/input
output=repair_design/dataset/output
python -m repair_design.dataset.util.export_case --dataset "$input/SWAT/SWaT_Dataset_Normal_v1.xlsx" --output-dir "$output/SWaT_Normal_v1_all_mixed3_d0p05_s0" --density 0.05 --pattern mixed3 --seed 0
python -m repair_design.dataset.util.export_case --dataset "$input/AEP/energydata_complete.csv" --output-dir "$output/AEP_all_mixed3_d0p05_s0" --density 0.05 --pattern mixed3 --seed 0
python -m repair_design.dataset.util.export_case --dataset "$input/exchange_rate/exchange_rate.txt" --output-dir "$output/exchange_rate_all_mixed3_d0p05_s0" --density 0.05 --pattern mixed3 --seed 0
python -m repair_design.dataset.util.export_case --dataset "$input/PSM/train.csv" --output-dir "$output/PSM_train_all_mixed3_d0p05_s0" --density 0.05 --pattern mixed3 --seed 0 --max-interpolation-gap 1573
```

## Construction code

- `util/export_case.py` loads the source series, applies dataset-specific preprocessing, and writes the three case files.
- `util/reference_constraint_protocol.py` constructs the row and column templates and injects synthetic errors. Its mixed scheme assigns approximately 40% of the corrupted cells to additive noise, 40% to point replacement, and the remainder to contiguous level shifts. The three sets of cells are disjoint.
- `util/case_identity.py` hashes the case metadata and arrays for reproducibility checks.

Place downloaded files in `input/`. The exporter creates `output/` and writes the selected case there. Both directories are local to each checkout.
