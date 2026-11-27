"""Controlled, reference-consistent semi-synthetic construction (not physical discovery)."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .case_identity import identity
from ...experiments.core.general_linear_conditioned_benchmark import Spec, build_system

DEFAULT_IDF_DATA = Path(__file__).resolve().parents[4] / "datasets" / "idf.csv"

VERSION = 'reference-constraints-v2'
TEMPORAL = {
    'lag1': ((0, 1), (1., -1.)),
    'accel1': ((0, 1, 2), (1., -2., 1.)),
}


@dataclass(frozen=True)
class Config:
    row_arity_min: int = 3
    row_arity_max: int = 5
    row_participation_min: int = 1
    row_participation_max: int = 2
    row_participation_target: float = 1.5
    structure_seed: int = 0
    temporal_order: int = 2
    allow_manual_rows: bool = True
    envelope_margin: float = .02
    min_width: float = .04


@dataclass(frozen=True)
class DataSplit:
    """Named IDF-compatible defaults; generic ratios use consecutive blocks."""
    discovery_end: int = 6000
    selection_end: int = 8000
    reference_start: int = 10000

    def validate(self, total_rows):
        endpoints = (self.discovery_end, self.selection_end, self.reference_start)
        if (any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) for v in endpoints)
                or self.discovery_end < 2
                or self.selection_end-self.discovery_end < 2
                or self.reference_start < self.selection_end
                or total_rows-self.reference_start < 3):
            raise ValueError('split requires >=2 fitting rows, >=2 selection rows, '
                             'and >=3 reference rows; specify endpoints or split ratios')
        return self

    @classmethod
    def from_ratios(cls, total_rows, discovery_fraction=.3, selection_fraction=.1):
        fractions = np.asarray([discovery_fraction, selection_fraction], dtype=float)
        if (not np.isfinite(fractions).all() or (fractions <= 0).any()
                or fractions.sum() >= 1):
            raise ValueError('positive fitting/selection fractions must sum to less than one')
        end = int(total_rows*discovery_fraction)
        selected_end = end+int(total_rows*selection_fraction)
        return cls(end, selected_end, selected_end).validate(total_rows)


def add_split_arguments(parser):
    parser.add_argument('--discovery-end', type=int)
    parser.add_argument('--selection-end', type=int)
    parser.add_argument('--reference-start', type=int)
    parser.add_argument('--split-ratios', nargs=2, type=float, metavar=('FIT', 'SELECT'),
                        help='fractions of all rows; remaining consecutive rows form reference pool')


def split_from_arguments(args, total_rows, *, auto_default=False):
    endpoints = (args.discovery_end, args.selection_end, args.reference_start)
    if args.split_ratios is not None:
        if any(v is not None for v in endpoints):
            raise ValueError('choose explicit split endpoints or ratios, not both')
        return DataSplit.from_ratios(total_rows, *args.split_ratios)
    if any(v is not None for v in endpoints):
        if any(v is None for v in endpoints):
            raise ValueError('explicit split requires all three endpoints')
        return DataSplit(*endpoints).validate(total_rows)
    return (DataSplit.from_ratios(total_rows) if auto_default else DataSplit().validate(total_rows))


def normalize_reference_data(source, split):
    source = matrix(source)
    split.validate(len(source))
    training = source[:split.discovery_end]
    location = training.mean(0)
    scale = np.maximum(training.std(0), .01)
    return (source-location)/scale, location, scale


@dataclass(frozen=True)
class Rule:
    kind: str
    attrs: tuple
    lags: tuple
    coeffs: tuple
    lower: float
    upper: float
    selection_r2: float | None = None
    origin: str = 'fitted'


def matrix(value):
    value = np.asarray(value, dtype=float)
    if value.ndim != 2 or min(value.shape) < 2 or not np.isfinite(value).all():
        raise ValueError('require finite matrix with at least two rows and two attributes')
    return value


def values(reference, attrs, lags, coeffs):
    span = max(lags)
    if len(reference) <= span:
        raise ValueError('reference too short for requested temporal span')
    result = np.zeros(len(reference)-span)
    for attr, lag, coefficient in zip(attrs, lags, coeffs):
        result += coefficient*reference[span-lag:len(reference)-lag, attr]
    return result


def bounds(expression, config):
    low, high = float(expression.min()), float(expression.max())
    center = .5*(low+high)
    half = max(.5*(high-low), .5*config.min_width)
    half *= 1+config.envelope_margin
    return center-half, center+half


def partitionable(count, minimum, maximum):
    return count == 0 or (count+maximum-1)//maximum <= count//minimum


def row_groups(discovery, config):
    """Partition participation layers, not one target model per attribute."""
    m = discovery.shape[1]
    lo, hi = config.row_arity_min, min(config.row_arity_max,m)
    if not partitionable(m,lo,hi):
        raise ValueError('attribute count cannot be partitioned with requested row arities')
    rng = np.random.default_rng(config.structure_seed)
    with np.errstate(invalid='ignore',divide='ignore'):
        correlation = np.nan_to_num(np.corrcoef(discovery,rowvar=False),nan=0.)
    base = int(np.floor(config.row_participation_target))
    requested_extra = round(m*(config.row_participation_target-base))
    feasible = [q for q in range(m+1) if partitionable(q,lo,hi)]
    extra = min(feasible,key=lambda q:(abs(q-requested_extra),q))
    layers = [rng.permutation(m).tolist() for _ in range(base)]
    if extra:
        layers.append(rng.choice(m,extra,replace=False).tolist())
    groups = []
    for remaining in layers:
        while remaining:
            sizes = [size for size in range(lo,min(hi,len(remaining))+1)
                     if partitionable(len(remaining)-size,lo,hi)]
            size = int(rng.choice(sizes))
            anchor = remaining[0]
            peers = sorted(remaining[1:],key=lambda a:(-abs(correlation[anchor,a]),a))[:size-1]
            group = (anchor,*peers)
            groups.append(group)
            used = set(group)
            remaining = [a for a in remaining if a not in used]
    return groups


def participation(rules, m):
    degree = np.zeros(m,dtype=int)
    for rule in rules:
        if rule.kind == 'row':
            for attr,coefficient in zip(rule.attrs,rule.coeffs):
                if abs(coefficient)>1e-12:
                    degree[attr] += 1
    return degree


def build_rules(discovery, selection, reference, config):
    """Choose structures on development data; cover full declared clean reference.

    Bounds deliberately see pristine reference values. This is oracle/reference
    calibration for a controlled benchmark, not held-out constraint generalization.
    """
    discovery, selection, reference = map(matrix, (discovery, selection, reference))
    m = reference.shape[1]
    if discovery.shape[1] != m or selection.shape[1] != m:
        raise ValueError('attribute counts must match')
    if (not isinstance(config.row_arity_min,int) or not isinstance(config.row_arity_max,int)
            or not 2 <= config.row_arity_min <= config.row_arity_max or config.row_arity_min > m):
        raise ValueError('invalid parameterized row arity interval')
    if (not isinstance(config.row_participation_min,int) or not isinstance(config.row_participation_max,int)
            or not 0 <= config.row_participation_min <= config.row_participation_max
            or not np.isfinite(config.row_participation_target)
            or not config.row_participation_min <= config.row_participation_target <= config.row_participation_max):
        raise ValueError('invalid row participation bounds/target')
    if not isinstance(config.structure_seed,int) or config.structure_seed<0:
        raise ValueError('invalid structure seed')
    if config.temporal_order not in (1,2):
        raise ValueError('temporal order must be 1 or 2; maximum span is two steps')
    if not np.isfinite(config.envelope_margin) or config.envelope_margin < 0:
        raise ValueError('invalid envelope margin')
    if not np.isfinite(config.min_width) or config.min_width <= 0:
        raise ValueError('invalid minimum width')
    rules, signatures = [], set()
    for group in row_groups(discovery,config):
        choices = []
        for target in group:
            predictors = tuple(a for a in group if a!=target)
            design = np.column_stack((discovery[:, predictors], np.ones(len(discovery))))
            beta,_,rank,_ = np.linalg.lstsq(design, discovery[:, target], rcond=None)
            if rank < design.shape[1] or np.std(discovery[:,target])<1e-12:
                continue
            error = selection[:, target]-selection[:, predictors]@beta[:-1]-beta[-1]
            score = 1-float(np.mean(error**2))/max(float(np.var(selection[:, target])), 1e-8)
            attrs, coeffs = (target,*predictors), (1.,*map(float,-beta[:-1]))
            expression = values(reference, attrs, (0,)*len(attrs), coeffs)
            low, high = bounds(expression, config)
            choices.append(Rule('row',attrs,(0,)*len(attrs),coeffs,low,high,score))
        choices.sort(key=lambda rule:(rule.selection_r2,rule.attrs),reverse=True)
        if config.allow_manual_rows:
            for target in group:
                attrs = (target,*(a for a in group if a!=target))
                coeffs = (1.,*((-1./(len(attrs)-1),)*(len(attrs)-1)))
                low,high = bounds(values(reference,attrs,(0,)*len(attrs),coeffs),config)
                choices.append(Rule('row',attrs,(0,)*len(attrs),coeffs,low,high,None,'manual'))
        for rule in choices:
            vector = np.zeros(m); vector[list(rule.attrs)] = rule.coeffs
            nonzero = np.flatnonzero(abs(vector)>1e-12)
            if len(nonzero)!=len(group):
                continue
            vector /= np.linalg.norm(vector)
            if vector[nonzero[0]]<0:
                vector = -vector
            signature = tuple(np.round(vector,10))
            if signature in signatures:
                continue
            signatures.add(signature);rules.append(rule)
            break
        else:
            raise ValueError('group cannot provide a distinct full-support rule; change structure parameters')
    degrees = participation(rules,m)
    if (degrees<config.row_participation_min).any() or (degrees>config.row_participation_max).any():
        raise ValueError('realized participation outside requested bounds')
    for name in ('lag1','accel1')[:config.temporal_order]:
        lags, fixed = TEMPORAL[name]
        for attr in range(m):
            attrs = (attr,)*len(lags)
            coeffs = fixed
            low, high = bounds(values(reference,attrs,lags,coeffs), config)
            rules.append(Rule(name,attrs,lags,coeffs,low,high,None,'stencil'))
    return rules


def diagnose(reference, dirty, mask, rules):
    reference, dirty = matrix(reference), matrix(dirty)
    if reference.shape != dirty.shape or mask.shape != reference.shape:
        raise ValueError('case dimensions mismatch')
    linked = np.zeros(mask.shape,bool)
    energies, deviations = [], []
    for rule in rules:
        original = values(reference,rule.attrs,rule.lags,rule.coeffs)
        observed = values(dirty,rule.attrs,rule.lags,rule.coeffs)
        deviations.append(float(np.maximum(np.maximum(rule.lower-original,original-rule.upper),0).max()))
        violation = np.maximum(np.maximum(rule.lower-observed,observed-rule.upper),0)/(rule.upper-rule.lower)
        energies.append(float(np.mean(violation**2)))
        positions = np.flatnonzero(violation>1e-10)+max(rule.lags)
        for attr, lag, coefficient in zip(rule.attrs,rule.lags,rule.coeffs):
            if abs(coefficient)>1e-12:
                linked[positions-lag,attr] = True
    return dict(reference_max_violation=max(deviations), observed_max_rms=float(np.sqrt(max(energies))),
                injected_cells=int(mask.sum()), linked_injected=int((linked&mask).sum()),
                linked_fraction=float(linked[mask].mean()) if mask.any() else None)


def instantiate(reference, dirty, rules, k=.05, fixed_scale=None):
    """General sparse system. Existing lag-one rolling builder is NOT used here."""
    reference, dirty = matrix(reference), matrix(dirty)
    if reference.shape != dirty.shape or not np.isfinite(k) or k < 0:
        raise ValueError('invalid case or K')
    n, m = reference.shape
    specs = []
    for group, rule in enumerate(rules):
        for t in range(max(rule.lags), n):
            cells = tuple((t-lag)*m+attr for attr,lag in zip(rule.attrs,rule.lags))
            specs.append(Spec(cells,rule.coeffs,rule.lower,rule.upper,group,rule.kind))
    system = replace(build_system(dirty,reference,specs), k_tolerance=k)
    if fixed_scale is not None:
        scale = np.asarray(fixed_scale,dtype=float)
        if scale.shape != (m,) or not np.isfinite(scale).all() or (scale<=0).any():
            raise ValueError('invalid frozen attribute scale')
        system = replace(system, scale=np.tile(scale,n))
    return system


def make_benchmark_case(n,seed,density,pattern,k=.05,*,test_start=None,m=None,
                        config=None,dataset=None,split=None):
    """One frozen construction shared by optimizer and generalized rolling method."""
    import pandas as pd
    from ..core.wide_scale_benchmark import evaluate
    source_path = DEFAULT_IDF_DATA if dataset is None else Path(dataset)
    source = pd.read_csv(source_path).to_numpy(float)
    if split is None:
        custom = dataset is not None and source_path.resolve() != DEFAULT_IDF_DATA.resolve()
        split = DataSplit.from_ratios(len(source)) if custom else DataSplit().validate(len(source))
    split.validate(len(source))
    test_start = split.reference_start if test_start is None else test_start
    if n<3 or test_start<split.reference_start or test_start+n>len(source):
        raise ValueError('requested repair block must lie inside configured reference pool')
    if m is None:
        m = source.shape[1]
    if m<3 or m>source.shape[1]:
        raise ValueError('invalid attribute count')
    # A fixed prefix subset keeps column selection independent of repair results.
    source = source[:,:m]
    z, _, _ = normalize_reference_data(source,split)
    train = z[:split.discovery_end]
    selection = z[split.discovery_end:split.selection_end]
    pool = z[split.reference_start:]
    config = Config() if config is None else config
    rules = build_rules(train,selection,pool,config)
    reference = z[test_start:test_start+n]
    dirty,mask,meta = case(reference,rules,seed,density,pattern,k,replacement_reference=pool)
    frozen_scale = np.maximum(1.4826*np.median(abs(train-np.median(train,axis=0)),axis=0),.02)
    system = instantiate(reference,dirty,rules,k,frozen_scale)
    # Observations + frozen pristine attribute ranges define a common domain,
    # not per-cell true answers and not a +/-4 box around corrupted values.
    lower = np.minimum(pool.min(0),dirty.min(0))-1.
    upper = np.maximum(pool.max(0),dirty.max(0))+1.
    system = replace(system,variable_lower=np.tile(lower,n),variable_upper=np.tile(upper,n))
    row_by_t,col_by_t = [[] for _ in range(n)],[[] for _ in range(n)]
    for j,(cells,coeffs) in enumerate(zip(system.cells,system.coeffs)):
        t = int(cells.max()//m)
        rule = rules[int(system.groups[j])]
        spec = Spec(tuple(map(int,cells)),tuple(map(float,coeffs)),float(system.lower[j]),
                    float(system.upper[j]),int(system.groups[j]),rule.kind)
        (row_by_t if rule.kind=='row' else col_by_t)[t].append(spec)
    meta.update(config=asdict(config),data_split=asdict(split),test_start=test_start,n=n,m=m,
                dataset_hash=identity({},source),rules_hash=identity([asdict(r) for r in rules]),
                domain_hash=identity({},system.variable_lower,system.variable_upper),
                reference_max_rms=evaluate(system,system.clean)['max_rms'],
                observed_max_rms=evaluate(system,system.original)['max_rms'],
                reference_role='feasible_reference',constraints=len(system.cells),
                row_templates=sum(r.kind=='row' for r in rules),
                column_templates=sum(r.kind!='row' for r in rules),
                row_degrees=participation(rules,m).tolist())
    meta['case_id'] = identity({name:value for name,value in meta.items() if name!='k'},system.scale)
    return system,row_by_t,col_by_t,mask,meta


def inject_errors(reference, seed, density, pattern, *, unit='cell', replacement_reference=None):
    """Two point mechanisms and a level shift, independent of constraints and K."""
    reference = matrix(reference)
    if not isinstance(seed,(int,np.integer)) or seed < 0 or not np.isfinite(density) or not 0<=density<=.5:
        raise ValueError('invalid seed or density')
    if pattern not in ('noise','replacement','segment','mixed3') or unit not in ('cell','row_together'):
        raise ValueError('unknown pattern or density unit')
    if unit == 'row_together' and pattern not in ('noise','replacement'):
        raise ValueError('row_together applies only to point mechanisms')
    n,m = reference.shape
    rng = np.random.default_rng(np.random.SeedSequence([20261013,int(seed),n,m]))
    dirty, mask = reference.copy(), np.zeros(reference.shape,bool)
    count = round(n*m*density) if unit=='cell' else round(n*density)*m
    if pattern=='mixed3':
        q_noise, q_replacement = int(count*.4), int(count*.4)
        quotas = dict(noise=q_noise,replacement=q_replacement,segment=count-q_noise-q_replacement)
    else:
        quotas = {pattern:count}
    blocks = []
    remaining = quotas.get('segment',0)
    attempts = 0
    while remaining:
        attempts += 1
        if attempts > max(1000,count*100):
            raise RuntimeError('segment support could not be placed; no case emitted')
        attr = int(rng.integers(m))
        length = min(remaining,int(rng.integers(64,min(256,n)+1)),n) if n>=64 else min(remaining,n)
        start = int(rng.integers(n-length+1)); stop = start+length
        if mask[start:stop,attr].any():
            continue
        shift = float(rng.choice([-1.,1.])*rng.uniform(.3,.7))
        dirty[start:stop,attr] += shift; mask[start:stop,attr] = True
        remaining -= length
        blocks.append(dict(kind='segment',attr=attr,start=start,stop=stop,shift=shift))
    replacement_reference = reference if replacement_reference is None else matrix(replacement_reference)
    if replacement_reference.shape[1] != m:
        raise ValueError('replacement reference attribute count mismatch')
    low, high = replacement_reference.min(0), replacement_reference.max(0)
    for kind in ('noise','replacement'):
        q = quotas.get(kind,0)
        if not q:
            continue
        if unit=='row_together':
            chosen_rows = rng.choice(n,q//m,replace=False)
            chosen = (chosen_rows[:,None]*m+np.arange(m)).reshape(-1)
            attrs = chosen % m
            if kind == 'replacement' and np.any(high[attrs]-low[attrs] <= 1e-8):
                raise ValueError('row_together replacement requires every attribute to vary')
        else:
            available = np.flatnonzero(~mask.reshape(-1))
            if kind == 'replacement':
                eligible_attributes = high-low > 1e-8
                eligible = eligible_attributes[np.arange(reference.size) % m]
                available = available[eligible[available]]
                if available.size < q:
                    raise ValueError('not enough nonconstant cells for replacement injection')
            chosen = rng.choice(available,q,replace=False)
        if kind=='noise':
            shifts = rng.normal(0,.35,q)
            shifts = np.sign(shifts+1e-12)*np.maximum(abs(shifts),.1)
            dirty.reshape(-1)[chosen] += shifts
        else:
            attrs = chosen % m
            draws = rng.uniform(low[attrs],high[attrs])
            equal = abs(draws-reference.reshape(-1)[chosen]) <= 1e-9
            for _ in range(10):
                if not equal.any():
                    break
                draws[equal] = rng.uniform(low[attrs[equal]],high[attrs[equal]])
                equal = abs(draws-reference.reshape(-1)[chosen]) <= 1e-9
            dirty.reshape(-1)[chosen] = draws
        mask.reshape(-1)[chosen] = True
        blocks.append(dict(kind=kind,cells=chosen.tolist()))
    if int(mask.sum())!=count or not np.array_equal(mask,abs(dirty-reference)>1e-9):
        raise ValueError('actual injection support differs from declared support')
    if not np.isfinite(dirty).all():
        raise ValueError('nonfinite corruption')
    return dirty,mask,dict(unit=unit,requested_density=density,actual_cell_density=float(mask.mean()),
                            actual_row_density=float(mask.any(1).mean()),injected_cells=count,
                            quotas=quotas,blocks=blocks)


def case(reference, rules, seed, density, pattern, k=.05, **injection_options):
    if not np.isfinite(k) or k < 0:
        raise ValueError('invalid K')
    dirty, mask, injection = inject_errors(reference,seed,density,pattern,**injection_options)
    metadata = dict(version=VERSION, seed=seed,density=density,pattern=pattern,
                    rules_hash=identity([asdict(rule) for rule in rules]),
                    input_hash=identity({},reference,dirty,mask), injection=injection)
    metadata['case_id'] = identity(metadata)
    metadata.update(k=k, **diagnose(reference,dirty,mask,rules))
    return dirty,mask,metadata
