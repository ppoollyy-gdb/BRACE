import argparse
import csv
import json
import mmap
import re
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from .solver import Constraint, InfeasibleRepairError, MTSCleanHard
from .solver_skip import MTSCleanSkip


def read_metadata(path):
    keep = {'format', 'shape', 'columns', 'evaluation_conventions', 'constraint_templates'}
    result = {}
    with Path(path).open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        fields = list(re.finditer(rb'^  "([^"\r\n]+)":\s*', mm, re.M))
        for i, field in enumerate(fields):
            key = field.group(1).decode()
            if key in keep:
                stop = fields[i+1].start() if i+1 < len(fields) else len(mm)
                result[key] = json.JSONDecoder().raw_decode(mm[field.end():stop].decode())[0]
    if keep - result.keys() or result['format'] != 'mtsclean-portable-case-v1':
        raise ValueError('expected the exporter\'s indented portable-case-v1 JSON')
    m = result['shape']['columns']
    if len(result['columns']) != m or len(set(result['columns'])) != m:
        raise ValueError('invalid column mapping')
    return result


def build_rules(meta, mode='hard', k=0.):
    if mode not in ('hard', 'pointwise') or not np.isfinite(k) or k < 0:
        raise ValueError('mode must be hard/pointwise and K must be finite and nonnegative')
    if mode == 'hard' and k != 0:
        raise ValueError('hard requires --k 0; use --mode pointwise for positive K')
    rules = []
    for spec in meta['constraint_templates']:
        terms = tuple((t['lag'], t['column_index'], t['coefficient']) for t in spec['terms'])
        start = max((lag for lag, _, _ in terms), default=0)
        if spec['applies_to_rows'] != {'start_inclusive': start,
                                      'stop_exclusive': meta['shape']['rows']}:
            raise ValueError('only full-series template ranges are supported')
        width = spec['upper'] - spec['lower']
        if not np.isfinite(width) or width <= 0 or not np.isfinite(spec['constant']):
            raise ValueError('template interval must have positive finite width')
        margin = k * width
        rules.append(Constraint(terms, spec['lower']-spec['constant']-margin,
                                spec['upper']-spec['constant']+margin))
    bounds = meta['evaluation_conventions']['variable_bounds_original_units']
    if len(bounds['lower']) != meta['shape']['columns'] or len(bounds['upper']) != len(bounds['lower']):
        raise ValueError('variable bounds do not match columns')
    rules += [Constraint(((0, j, 1.),), lo, hi)
              for j, (lo, hi) in enumerate(zip(bounds['lower'], bounds['upper']))]
    return rules


def csv_chunks(path, columns, rows):
    block_rows = 2000
    with Path(path).open(encoding='utf-8', newline='') as handle:
        if next(csv.reader(handle)) != columns:
            raise ValueError(f'CSV header mismatch: {path}')
        for start in range(0, rows, block_rows):
            size = min(block_rows, rows-start)
            block = np.loadtxt(handle, delimiter=',', max_rows=size, ndmin=2)
            if block.shape != (size, len(columns)) or not np.isfinite(block).all():
                raise ValueError(f'invalid or truncated CSV near row {start}: {path}')
            yield block


def run_case(case, *, rows='all', mode='hard', k=0., output_root=None,
             skip_infeasible=False):
    case = Path(case).resolve()
    meta = read_metadata(case / 'constraints.json')
    rules = build_rules(meta, mode, k)
    cleaner = MTSCleanSkip(rules) if skip_infeasible else MTSCleanHard(rules)
    repair_seconds = 0.
    if rows != 'all' and (not isinstance(rows, int) or rows < 1):
        raise ValueError('rows must be positive or all')
    target = meta['shape']['rows'] if rows == 'all' else min(rows, meta['shape']['rows'])
    root = Path(output_root) if output_root else Path('results')
    suffix = '_skip' if skip_infeasible else ''
    label = f'{mode}_k{str(k).replace(".", "p")}_n{target}{suffix}_{uuid4().hex[:8]}'
    folder = root / case.name / label
    folder.mkdir(parents=True, exist_ok=False)
    print(f'[{case.name}] mode={mode}, K={k}, skip={skip_infeasible}, '
          f'target={target}; results={folder}', flush=True)
    destination = folder / 'repaired.csv'
    history = np.empty((0, meta['shape']['columns']))
    completed = skipped_total = 0
    try:
        with destination.open('w', encoding='utf-8', newline='') as output:
            csv.writer(output).writerow(meta['columns'])
            for dirty in csv_chunks(case / 'dirty.csv', meta['columns'], target):
                tick = perf_counter()
                try:
                    if skip_infeasible:
                        repaired, skipped = cleaner.clean_with_report(dirty, history=history)
                    else:
                        repaired = cleaner.clean(dirty, history=history)
                except InfeasibleRepairError as error:
                    raise InfeasibleRepairError(completed + error.row) from error
                finally:
                    repair_seconds += perf_counter() - tick
                if skip_infeasible:
                    skipped_total += len(skipped)
                    cleaner.skipped_rows.clear()
                    cleaner.skip_messages.clear()
                np.savetxt(output, repaired, delimiter=',', fmt='%.17g')
                output.flush()
                combined = np.concatenate((history, repaired))
                history = combined[-cleaner.max_lag:].copy() if cleaner.max_lag else combined[:0]
                completed += len(repaired)
                print(f'[{case.name}] {completed}/{target} rows, skipped={skipped_total}', flush=True)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    finally:
        print(f'[{case.name}] repair_seconds={repair_seconds:.6f}', flush=True)
    print(f'[{case.name}] repaired CSV: {destination.resolve()}', flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', '--data-root', dest='data_dir', type=Path, required=True,
                        help='portable case directory, or parent directory containing cases')
    parser.add_argument('--rows', default='all', help='prefix rows or all (default: all)')
    parser.add_argument('--mode', choices=['hard', 'pointwise'], default='hard')
    parser.add_argument('--k', type=float, default=0., help='nonnegative normalized interval relaxation')
    parser.add_argument('--skip-infeasible', '--skip', action='store_true',
                        help='skip locally infeasible rows and continue')
    parser.add_argument('--output-root', type=Path, default=Path('results'))
    args = parser.parse_args()
    try:
        rows = 'all' if args.rows == 'all' else int(args.rows)
        if rows != 'all' and rows < 1:
            raise ValueError('rows must be positive')
        if not np.isfinite(args.k) or args.k < 0:
            raise ValueError('K must be finite and nonnegative')
        if args.mode == 'hard' and args.k != 0:
            raise ValueError('hard requires --k 0; use --mode pointwise for positive K')
    except ValueError as error:
        parser.error(str(error))
    if not args.data_dir.is_dir():
        parser.error(f'data directory does not exist: {args.data_dir}')
    cases = ([args.data_dir] if (args.data_dir / 'constraints.json').is_file()
             else sorted(p.parent for p in args.data_dir.glob('*/constraints.json')))
    if not cases:
        parser.error(f'no constraints.json found in {args.data_dir} or its case subdirectories')
    success = True
    for case in cases:
        try:
            run_case(case, rows=rows, mode=args.mode, k=args.k,
                     output_root=args.output_root, skip_infeasible=args.skip_infeasible)
        except KeyboardInterrupt:
            return 130
        except (ValueError, RuntimeError, OSError) as error:
            print(f'[{case.name}] failed: {error}', file=sys.stderr, flush=True)
            success = False
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
