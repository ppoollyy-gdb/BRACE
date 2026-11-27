"""Build a portable dirty time-series file and its matching constraints JSON.

The exported data is in the source's original units. Constraint coefficients
are transformed from the construction's standardized space so the JSON applies
directly to the exported CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import sys
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

# Support both `python -m util.export_case` from dataset/ and the full
# `python -m repair_design.dataset.util.export_case` package invocation.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repair_design.dataset.util.reference_constraint_protocol import (
    Config,
    DataSplit,
    build_rules,
    diagnose,
    inject_errors,
    identity,
    normalize_reference_data,
    VERSION,
)

DATASET_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = DATASET_DIR / "input"
DEFAULT_OUTPUT_DIR = DATASET_DIR / "output"
WADI_MAX_INTERPOLATION_GAP = 10
_XLSX_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _column_number(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref).group(0)
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - ord("A") + 1
    return number


def _xlsx_shared_strings(archive: ZipFile) -> list[str]:
    """Read shared strings incrementally; avoids loading the 1GB sheet XML."""
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    result = []
    for _, element in ET.iterparse(archive.open("xl/sharedStrings.xml"), events=("end",)):
        if element.tag == f"{{{_XLSX_NS}}}si":
            result.append("".join((node.text or "") for node in element.iter(
                f"{{{_XLSX_NS}}}t")))
            element.clear()
    return result


def _xlsx_value(cell, shared_strings):
    value = cell.find(f"{{{_XLSX_NS}}}v")
    if value is None or value.text is None:
        return None
    if cell.attrib.get("t") == "s":
        return shared_strings[int(value.text)]
    return value.text


def _clean_tag_name(name: str) -> str:
    """Reduce WADI's absolute Windows OPC paths to stable tag identifiers."""
    name = str(name).strip().strip("\ufeff")
    if "\\" in name:
        name = name.rstrip("\\").split("\\")[-1]
    return name.strip()


def _load_swat_xlsx(dataset: Path) -> tuple[pd.DataFrame, dict]:
    """Read SWaT's two-header-row XLSX using only the Python standard library."""
    main_ns = f"{{{_XLSX_NS}}}"
    with ZipFile(dataset) as archive:
        shared = _xlsx_shared_strings(archive)
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relation_targets = {entry.attrib["Id"]: entry.attrib["Target"]
                            for entry in relationships}
        first_sheet = workbook.find(f"{main_ns}sheets/{main_ns}sheet")
        if first_sheet is None:
            raise ValueError("XLSX input has no worksheets")
        relation_id = first_sheet.attrib[f"{{{_DOC_REL_NS}}}id"]
        target = relation_targets[relation_id]
        sheet_path = (target.lstrip("/") if target.startswith("/") else
                      posixpath.normpath(posixpath.join("xl", target)))

        header_by_index = None
        data_chunks = []
        chunk_rows = []
        label_counts = {}
        row_count = 0
        feature_indices = None
        label_index = None
        for _, element in ET.iterparse(archive.open(sheet_path), events=("end",)):
            if element.tag != f"{main_ns}row":
                continue
            row_index = int(element.attrib["r"])
            cells = element.findall(f"{main_ns}c")
            if header_by_index is None:
                # SWaT v0 has a units/group row followed by its actual headers.
                values = {_column_number(cell.attrib["r"]): _xlsx_value(cell, shared)
                          for cell in cells}
                normalized = {i: (value.strip() if isinstance(value, str) else value)
                              for i, value in values.items()}
                if "Timestamp" in normalized.values() and "Normal/Attack" in normalized.values():
                    header_by_index = values
                    label_index = next(i for i, name in normalized.items()
                                       if name == "Normal/Attack")
                    excluded = {"Timestamp", "Normal/Attack", "Label", "Attack"}
                    feature_indices = [i for i, name in normalized.items()
                                       if name is not None and str(name) not in excluded]
                    if len(feature_indices) < 3:
                        raise ValueError("SWaT header did not expose at least 3 sensor columns")
                element.clear()
                continue
            if row_index > 2:
                by_index = {_column_number(cell.attrib["r"]): cell for cell in cells}
                current = np.full(len(feature_indices), np.nan, dtype=float)
                for j, source_index in enumerate(feature_indices):
                    cell = by_index.get(source_index)
                    if cell is None:
                        continue
                    raw = _xlsx_value(cell, shared)
                    if raw is not None and str(raw).strip():
                        try:
                            current[j] = float(raw)
                        except ValueError as exc:
                            name = header_by_index[source_index]
                            raise ValueError(f"non-numeric SWaT sensor value in {name}: {raw!r}") from exc
                chunk_rows.append(current)
                row_count += 1
                if label_index in by_index:
                    label = _xlsx_value(by_index[label_index], shared)
                    label_counts[str(label)] = label_counts.get(str(label), 0) + 1
                if len(chunk_rows) >= 8192:
                    data_chunks.append(np.asarray(chunk_rows, dtype=float))
                    chunk_rows.clear()
            element.clear()
        if header_by_index is None:
            raise ValueError("could not find SWaT header row with Timestamp and Normal/Attack")
        if chunk_rows:
            data_chunks.append(np.asarray(chunk_rows, dtype=float))

    values = np.concatenate(data_chunks, axis=0)
    names = [_clean_tag_name(header_by_index[index]) for index in feature_indices]
    if len(names) != len(set(names)):
        raise ValueError("SWaT sensor header names are not unique after normalization")
    missing_per_column = np.isnan(values).sum(axis=0)
    if missing_per_column.any():
        bad = [(names[i], int(count)) for i, count in enumerate(missing_per_column) if count]
        raise ValueError(f"SWaT sensor columns contain missing values; refusing silent imputation: {bad}")
    frame = pd.DataFrame(values, columns=names)
    info = {
        "format": "SWaT_xlsx",
        "sheet": first_sheet.attrib["name"],
        "header_row_1based": 2,
        "source_rows": int(row_count),
        "source_columns_including_metadata_and_label": int(len(header_by_index)),
        "retained_sensor_columns": int(len(names)),
        "dropped_metadata_columns": ["Timestamp"],
        "dropped_label_columns": ["Normal/Attack"],
        "label_counts_dropped": label_counts,
        "fully_empty_columns_dropped": [],
        "missing_cells_imputed": 0,
    }
    return frame, info


def _interpolate_internal_gaps(numeric: pd.DataFrame, max_gap: int):
    """Preserve rows; explicitly reject boundary gaps and gaps over the limit."""
    if not isinstance(max_gap, int) or max_gap < 0:
        raise ValueError('max interpolation gap must be a nonnegative integer')
    missing_runs = []
    for column in numeric.columns:
        missing_rows = np.flatnonzero(numeric[column].isna().to_numpy())
        if not len(missing_rows):
            continue
        runs = np.split(missing_rows, np.flatnonzero(np.diff(missing_rows) > 1) + 1)
        for run in runs:
            start, end = int(run[0]), int(run[-1])
            length = end-start+1
            if start == 0 or end == len(numeric)-1:
                raise ValueError(f'missing run at series boundary in {column}: {start}-{end}')
            if length > max_gap:
                raise ValueError(f'missing run exceeds {max_gap} samples in {column}: '
                                 f'{start}-{end} ({length})')
            missing_runs.append(dict(column=str(column), start_row_zero_based=start,
                                     end_row_zero_based=end, length=length))
    return numeric.interpolate(method='linear', limit_area='inside'), missing_runs


def _load_wadi_csv(dataset: Path, max_interpolation_gap: int = WADI_MAX_INTERPOLATION_GAP
                   ) -> tuple[pd.DataFrame, dict]:
    """Skip WADI's four-line preamble and clean its metadata/empty channels."""
    raw = pd.read_csv(dataset, skiprows=4, low_memory=False)
    if len(raw.columns) < 7 or [str(c).strip().casefold() for c in raw.columns[:3]] != [
            "row", "date", "time"]:
        raise ValueError("WADI layout expected a 4-line preamble then Row,Date,Time,... header")
    metadata_columns = [str(c) for c in raw.columns[:3]]
    feature_raw = raw.iloc[:, 3:].copy()
    normalized_names = [_clean_tag_name(name) for name in feature_raw.columns]
    if len(normalized_names) != len(set(normalized_names)):
        raise ValueError("WADI tag names are not unique after removing Windows path prefixes")
    feature_raw.columns = normalized_names
    numeric = feature_raw.apply(pd.to_numeric, errors="coerce")
    invalid = feature_raw.notna() & numeric.isna()
    if invalid.to_numpy().any():
        positions = np.argwhere(invalid.to_numpy())[:5]
        examples = [(normalized_names[int(col)], str(feature_raw.iloc[int(row), int(col)]))
                    for row, col in positions]
        raise ValueError(f"WADI has non-empty, non-numeric sensor values: {examples}")
    empty_columns = [str(c) for c in numeric.columns[numeric.isna().all()]]
    numeric = numeric.drop(columns=empty_columns)
    missing_cells = int(numeric.isna().to_numpy().sum())
    # Fill only short, internal gaps; unlike forward-fill, linear interpolation
    # uses both observed endpoints and does not flatten a whole missing segment.
    numeric, missing_runs = _interpolate_internal_gaps(numeric, max_interpolation_gap)
    if numeric.empty or numeric.isna().to_numpy().any():
        raise ValueError("WADI has a sensor column that remains missing after cleaning")
    info = {
        "format": "WADI_14days_csv",
        "header_row_1based": 5,
        "source_rows": int(len(raw)),
        "source_columns_including_metadata": int(len(raw.columns)),
        "dropped_metadata_columns": metadata_columns,
        "dropped_label_columns": [],
        "retained_sensor_columns": int(len(numeric.columns)),
        "fully_empty_columns_dropped": empty_columns,
        "missing_cells_imputed": missing_cells,
        "missing_runs": missing_runs,
        "maximum_missing_run": max((run["length"] for run in missing_runs), default=0),
        "imputation": (
            "linear interpolation by row index between observed endpoints; "
            f"only internal gaps up to {max_interpolation_gap} samples are accepted"
        ),
    }
    return numeric, info


def load_source_data(dataset: str | Path, *, max_interpolation_gap: int = 10
                     ) -> tuple[pd.DataFrame, dict]:
    """Load a supported source and return only clean numeric measurement columns."""
    dataset = Path(dataset).expanduser().resolve()
    if dataset.suffix.casefold() == ".xlsx":
        return _load_swat_xlsx(dataset)
    suffix = dataset.suffix.casefold()
    if suffix not in ('.csv', '.txt'):
        raise ValueError("input must be a CSV, XLSX or headerless comma-separated TXT file")
    with dataset.open("r", encoding="utf-8-sig", errors="replace") as handle:
        first_line = handle.readline()
    if first_line.startswith("Created:"):
        return _load_wadi_csv(dataset, max_interpolation_gap)
    frame = pd.read_csv(dataset, header=None if suffix == '.txt' else 0)
    if suffix == '.txt':
        frame.columns = [f'feature_{i}' for i in range(len(frame.columns))]
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("input CSV must have rows and unique column names")
    metadata = [str(c) for c in frame.columns if str(c).strip().casefold() in
                {'date', 'datetime', 'timestamp', 'timestamp_(min)'}]
    time_order = {}
    for column in metadata:
        values = frame[column]
        ordered = (pd.to_numeric(values, errors='raise') if pd.api.types.is_numeric_dtype(values)
                   else pd.to_datetime(values, errors='raise'))
        if ordered.isna().any() or not ordered.is_monotonic_increasing:
            raise ValueError(f'time metadata must be present and ordered: {column}')
        time_order[column] = dict(first=str(values.iloc[0]), last=str(values.iloc[-1]),
                                  monotonic_increasing=True)
    numeric = frame.drop(columns=metadata).apply(pd.to_numeric, errors='raise')
    empty_columns = [str(c) for c in numeric.columns[numeric.isna().all()]]
    numeric = numeric.drop(columns=empty_columns)
    missing_cells = int(numeric.isna().to_numpy().sum())
    numeric, missing_runs = _interpolate_internal_gaps(numeric, max_interpolation_gap)
    if numeric.empty or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError('measurement columns must be finite after source cleanup')
    info = {
        "format": "headerless_numeric_txt" if suffix == '.txt' else "numeric_csv",
        "header_row_1based": None if suffix == '.txt' else 1,
        "source_rows": int(len(frame)),
        "source_columns_including_metadata": int(len(frame.columns)),
        "retained_sensor_columns": int(len(numeric.columns)),
        "dropped_metadata_columns": metadata,
        "time_order": time_order,
        "dropped_label_columns": [],
        "fully_empty_columns_dropped": empty_columns,
        "missing_cells_imputed": missing_cells,
        "missing_runs": missing_runs,
        "maximum_missing_run": max((run['length'] for run in missing_runs), default=0),
        "maximum_interpolation_gap_allowed": max_interpolation_gap,
        "imputation": 'linear interpolation by row index between observed endpoints; internal gaps only',
    }
    return numeric, info


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_templates(rules, columns, location, scale, n):
    """Serialize templates as affine constraints over original-unit columns."""
    templates = []
    for group_id, rule in enumerate(rules):
        terms = []
        constant = 0.0
        for attr, lag, coefficient in zip(rule.attrs, rule.lags, rule.coeffs):
            raw_coefficient = float(coefficient / scale[attr])
            constant -= raw_coefficient * float(location[attr])
            terms.append({
                "column_index": int(attr),
                "column_name": str(columns[attr]),
                "lag": int(lag),
                "coefficient": raw_coefficient,
            })
        templates.append({
            "template_id": int(group_id),
            "group_id": int(group_id),
            "kind": rule.kind,
            "terms": terms,
            "constant": float(constant),
            "lower": float(rule.lower),
            "upper": float(rule.upper),
            "applies_to_rows": {
                "start_inclusive": int(max(rule.lags)),
                "stop_exclusive": int(n),
            },
            "selection_r2": (None if rule.selection_r2 is None
                             else float(rule.selection_r2)),
            "origin": rule.origin,
        })
    return templates


def export_case(
    dataset: str | Path,
    output_dir: str | Path,
    *,
    n: int | str,
    seed: int,
    density: float,
    pattern: str,
    test_start: int | None = None,
    m: int | None = None,
    config: Config | None = None,
    split: DataSplit | None = None,
    source_frame: pd.DataFrame | None = None,
    source_info: dict | None = None,
) -> tuple[Path, Path]:
    """Export ``dirty.csv`` and ``constraints.json`` for one deterministic case."""
    dataset = Path(dataset).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not dataset.is_file():
        raise FileNotFoundError(dataset)

    if source_frame is None:
        frame, loaded_info = load_source_data(dataset)
        source_info = loaded_info if source_info is None else source_info
    else:
        frame = source_frame
        source_info = {} if source_info is None else source_info
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("input must have rows and unique measurement column names")
    if m is None:
        m = len(frame.columns)
    if not isinstance(m, int) or m < 3 or m > len(frame.columns):
        raise ValueError("m must select at least 3 existing numeric columns")
    selected = frame.iloc[:, :m].apply(pd.to_numeric, errors="raise")
    source = selected.to_numpy(dtype=float)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError("selected input columns must be finite numeric time series")
    columns = [str(name) for name in selected.columns]

    if split is None:
        split = DataSplit.from_ratios(len(source))
    split.validate(len(source))
    full_series = isinstance(n, str) and n.lower() == "all"
    if isinstance(n, str) and not full_series:
        raise ValueError("n must be a positive integer or 'all'")
    if full_series:
        n = len(source)
        if test_start not in (None, 0):
            raise ValueError("--test-start cannot be combined with n='all'")
        test_start = 0
    else:
        n = int(n)
        if test_start is None:
            test_start = split.reference_start
        if (n < 3 or test_start < split.reference_start
                or test_start + n > len(source)):
            raise ValueError("repair block must fit inside the declared reference pool")

    config = Config() if config is None else config
    normalized, location, scale = normalize_reference_data(source, split)
    train = normalized[:split.discovery_end]
    selection = normalized[split.discovery_end:split.selection_end]
    # Full-series mode keeps the fitting/selection split for rule structure,
    # but calibrates interval envelopes on the complete pristine source before
    # injecting errors. This is deliberate reference-conditioned construction,
    # not a held-out generalization protocol.
    pool_start = 0 if full_series else split.reference_start
    pool = normalized[pool_start:]
    rules = build_rules(train, selection, pool, config)
    reference = normalized[test_start:test_start + n].copy()
    dirty_z, mask, injection = inject_errors(
        reference, seed, density, pattern,
        replacement_reference=pool,
    )
    rules_hash = identity([asdict(rule) for rule in rules])
    input_hash = identity({}, reference, dirty_z, mask)
    case_meta = {
        "version": VERSION,
        "seed": int(seed),
        "density": float(density),
        "pattern": pattern,
        "rules_hash": rules_hash,
        "input_hash": input_hash,
        "injection": injection,
        **diagnose(reference, dirty_z, mask, rules),
    }
    case_meta["case_id"] = identity({key: value for key, value in case_meta.items()
                                     if key not in ("reference_max_violation",)})

    # Preserve the pre-injection data next to its corrupted counterpart; both
    # files use the same selected rows, columns, and original measurement units.
    clean_frame = pd.DataFrame(source[test_start:test_start + n], columns=columns)
    clean_csv_text = clean_frame.to_csv(index=False, float_format="%.17g")

    # The dirty file remains interpretable in the original units. The affine
    # constants in constraints.json make the exported constraints equivalent.
    dirty_raw = dirty_z * scale + location
    dirty_frame = pd.DataFrame(dirty_raw, columns=columns)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_path = output_dir / "clean.csv"
    dirty_path = output_dir / "dirty.csv"
    constraints_path = output_dir / "constraints.json"
    dirty_csv_text = dirty_frame.to_csv(index=False, float_format="%.17g")

    fixed_scale_z = np.maximum(
        1.4826 * np.median(np.abs(train - np.median(train, axis=0)), axis=0),
        0.02,
    )
    pool_min, pool_max = pool.min(axis=0), pool.max(axis=0)
    dirty_min, dirty_max = dirty_z.min(axis=0), dirty_z.max(axis=0)
    domain_lower_z = np.minimum(pool_min, dirty_min) - 1.0
    domain_upper_z = np.maximum(pool_max, dirty_max) + 1.0
    raw_variable_lower = domain_lower_z * scale + location
    raw_variable_upper = domain_upper_z * scale + location

    mask_rows, mask_cols = np.nonzero(mask)
    templates = _portable_templates(rules, columns, location, scale, n)
    source_hash = _sha256_file(dataset)
    dirty_hash = hashlib.sha256(dirty_csv_text.encode("utf-8")).hexdigest()
    injection = dict(case_meta["injection"])
    injection["blocks"] = [
        {key: value for key, value in block.items() if key != "cells"}
        for block in injection.get("blocks", [])
    ]
    document = {
        "format": "mtsclean-portable-case-v1",
        "construction_version": "reference-constraints-v2",
        "data_file": dirty_path.name,
        "data_sha256": dirty_hash,
        "data_space": "original_units",
        "shape": {"rows": int(n), "columns": int(m)},
        "columns": columns,
        "source": {
            "filename": dataset.name,
            "sha256": source_hash,
            "row_start": int(test_start),
            "row_stop_exclusive": int(test_start + n),
            "import_and_cleaning": source_info,
        },
        "case": {
            "case_id": case_meta["case_id"],
            "input_hash": case_meta["input_hash"],
            "seed": int(seed),
            "density_requested": float(density),
            "density_actual": float(mask.mean()),
            "pattern": pattern,
            "injected_cells": int(mask.sum()),
            "injected_cell_coordinates_zero_based": [
                [int(row), int(col)] for row, col in zip(mask_rows, mask_cols)
            ],
            "injection": injection,
            "observed_max_rms": float(case_meta["observed_max_rms"]),
            "linked_injected": int(case_meta["linked_injected"]),
            "linked_fraction": case_meta["linked_fraction"],
        },
        "normalization": {
            "formula": "z=(raw-location)/scale",
            "location": [float(value) for value in location],
            "scale": [float(value) for value in scale],
            "movement_scale_in_standardized_space": [
                float(value) for value in fixed_scale_z
            ],
        },
        "evaluation_conventions": {
            "k_tolerance": "provided by each repair experiment; not used to construct this case",
            "change_threshold_standardized": 1e-4,
            "group_feasibility": (
                "For each group_id, RMS over its instantiated rows of "
                "max(lower-f, 0, f-upper)/(upper-lower) is compared with the "
                "experiment's K; groups are checked separately."
            ),
            "variable_bounds_original_units": {
                "lower": [float(value) for value in raw_variable_lower],
                "upper": [float(value) for value in raw_variable_upper],
            },
        },
        "construction_parameters": {
            "split": asdict(split),
            "config": asdict(config),
            "structure_seed": int(config.structure_seed),
            "output_scope": "full_series" if full_series else "held_out_block",
            "interval_calibration_rows": [int(pool_start), int(len(source))],
            "full_series_calibration_note": (
                "Constraints were calibrated on the complete pristine source; "
                "do not interpret as unseen-period constraint generalization."
                if full_series else None
            ),
        },
        "constraint_templates": templates,
        "constraint_hash": rules_hash,
    }
    json_text = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if dirty_path.exists() or constraints_path.exists():
        if (dirty_path.is_file() and constraints_path.is_file()
                and dirty_path.read_text(encoding="utf-8") == dirty_csv_text
                and constraints_path.read_text(encoding="utf-8") == json_text
                and (not clean_path.exists()
                     or (clean_path.is_file()
                         and clean_path.read_text(encoding="utf-8") == clean_csv_text))):
            if not clean_path.exists():
                clean_path.write_text(clean_csv_text, encoding="utf-8")
            return dirty_path, constraints_path
        raise FileExistsError(
            f"case output already exists and differs: {output_dir}; choose a new output directory"
        )
    clean_path.write_text(clean_csv_text, encoding="utf-8")
    dirty_path.write_text(dirty_csv_text, encoding="utf-8")
    constraints_path.write_text(json_text, encoding="utf-8")
    return dirty_path, constraints_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create clean/dirty CSV and portable constraints JSON from CSV/XLSX/TXT time series."
    )
    parser.add_argument("--dataset", type=Path,
                        help="input CSV/XLSX/TXT; if omitted, use the only supported file in dataset/input")
    parser.add_argument('--max-interpolation-gap', type=int, default=10,
                        help='maximum internal missing run to linearly interpolate (default: 10); '
                             'boundary gaps are always rejected')
    parser.add_argument("--output-dir", type=Path,
                        help="output directory; defaults to dataset/output/<case-name>")
    parser.add_argument("--n", default="all",
                        help="number of output rows; defaults to 'all' (complete input file)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--density", type=float, default=0.02)
    parser.add_argument("--pattern", choices=("noise", "replacement", "segment", "mixed3"),
                        default="noise")
    parser.add_argument("--m", type=int, help="number of leading numeric columns to use")
    parser.add_argument("--test-start", type=int)
    parser.add_argument("--discovery-end", type=int)
    parser.add_argument("--selection-end", type=int)
    parser.add_argument("--reference-start", type=int)
    parser.add_argument("--split-ratios", type=float, nargs=2, metavar=("FIT", "SELECT"))
    parser.add_argument("--row-arity", type=int, nargs=2, default=(3, 5), metavar=("MIN", "MAX"))
    parser.add_argument("--participation", type=int, nargs=2, default=(1, 2), metavar=("MIN", "MAX"))
    parser.add_argument("--participation-target", type=float, default=1.5)
    parser.add_argument("--structure-seed", type=int, default=0)
    parser.add_argument("--temporal-order", type=int, choices=(1, 2), default=2)
    parser.add_argument("--no-manual-rows", action="store_true")
    args = parser.parse_args()

    dataset = args.dataset
    if dataset is None:
        candidates = sorted([*DEFAULT_INPUT_DIR.glob("*.csv"),
                             *DEFAULT_INPUT_DIR.glob("*.xlsx"),
                             *DEFAULT_INPUT_DIR.glob("*.txt")])
        if len(candidates) != 1:
            parser.error(
                f"put exactly one CSV/XLSX/TXT in {DEFAULT_INPUT_DIR} or pass --dataset"
            )
        dataset = candidates[0]
    try:
        frame, source_info = load_source_data(dataset, max_interpolation_gap=args.max_interpolation_gap)
    except Exception as exc:
        parser.error(str(exc))
    n = args.n.lower() if args.n.lower() == "all" else None
    if n is None:
        try:
            n = int(args.n)
        except ValueError:
            parser.error("--n must be a positive integer or 'all'")
        if n < 3:
            parser.error("--n must be at least 3")
    output_dir = args.output_dir
    if output_dir is None:
        density_label = f"{args.density:g}".replace(".", "p")
        output_dir = DEFAULT_OUTPUT_DIR / (
            f"{dataset.stem}_n{n}_{args.pattern}_d{density_label}_s{args.seed}"
        )

    if args.split_ratios is not None:
        if any(value is not None for value in
               (args.discovery_end, args.selection_end, args.reference_start)):
            parser.error("choose --split-ratios or all three explicit split endpoints")
        # Need the full row count to resolve ratio-based boundaries.
        total_rows = len(frame)
        split = DataSplit.from_ratios(total_rows, *args.split_ratios)
    elif any(value is not None for value in
             (args.discovery_end, args.selection_end, args.reference_start)):
        if any(value is None for value in
               (args.discovery_end, args.selection_end, args.reference_start)):
            parser.error("explicit split requires all three split endpoints")
        split = DataSplit(args.discovery_end, args.selection_end, args.reference_start)
    else:
        total_rows = len(frame)
        split = DataSplit.from_ratios(total_rows)

    config = Config(
        row_arity_min=args.row_arity[0], row_arity_max=args.row_arity[1],
        row_participation_min=args.participation[0],
        row_participation_max=args.participation[1],
        row_participation_target=args.participation_target,
        structure_seed=args.structure_seed,
        temporal_order=args.temporal_order,
        allow_manual_rows=not args.no_manual_rows,
    )
    paths = export_case(
        dataset, output_dir, n=n, seed=args.seed,
        density=args.density, pattern=args.pattern,
        test_start=args.test_start, m=args.m, config=config, split=split,
        source_frame=frame, source_info=source_info,
    )
    print(json.dumps({"clean_csv": str(paths[0].with_name("clean.csv")),
                      "dirty_csv": str(paths[0]), "constraints_json": str(paths[1]),
                      "rows": int(len(frame)), "columns": int(len(frame.columns)),
                      "import_and_cleaning": source_info},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
