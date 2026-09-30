"""Read-only native BEM ingestion and explicit revision data partitions.

Raw W is tensile-positive, matching the manuscript force P. Models learn W.
Unobserved force tails are masked, never extrapolated as ground truth.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / 'data/raw/native_mat'
SEGMENTS = {90: (37, 16, 37), 120: (50, 20, 50), 150: (62, 26, 62)}
SCHEMA = 1


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def symlog(x):
    return np.sign(x) * np.log1p(np.abs(x)) / np.log(10.)


def invlog(x):
    with np.errstate(over='raise', invalid='raise'):
        return np.sign(x) * np.expm1(np.abs(x) * np.log(10.))


def phase_slices(intervals):
    a, b, c = map(int, intervals)
    return (slice(0, a), slice(a, a+b-1), slice(a+b-1, a+b+c-2))


def load_native(path):
    """Decode only required variables; never use rounded parameters in filenames."""
    blob = Path(path).read_bytes()
    raw_hash = hashlib.sha256(blob).hexdigest()
    d = loadmat(io.BytesIO(blob), simplify_cells=True, variable_names=['inputs', 'viscoresults'])
    inp, out = d['inputs'], d['viscoresults']
    prot = inp['prot']
    intervals = np.floor([inp[f'intervals{i}'] for i in (1, 2, 3)]).astype(int)
    if min(intervals) < 3:
        raise ValueError('At least three native samples per prescribed phase are required')
    expected = int(sum(intervals)-2)
    t = np.asarray(inp['param']['time'], dtype=float).reshape(-1)
    if len(t) != expected or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Native prescribed time grid is incomplete, nonfinite, or not increasing')
    x = np.asarray(out['alphavect'], dtype=float).reshape(-1)
    w = np.asarray(out['Wvect'], dtype=float).reshape(-1)
    if len(x) > expected or len(w) > expected:
        raise ValueError('Native fields exceed prescribed phase length')
    a, b, _ = intervals
    knots_t = t[[0, a-1, a+b-2, -1]]
    knots_x = [prot['alpha0'], prot['alphaload'], prot['alphaload'], prot['alphaunload']]
    prescribed = np.interp(t, knots_t, knots_x)
    good_x = np.isfinite(x)
    if not np.allclose(x[good_x], prescribed[:len(x)][good_x], atol=2e-5, rtol=2e-6):
        raise ValueError('Recorded indentation disagrees with the prescribed piecewise-linear history')
    # Retain actual input values where recorded; fill missing input with the prescribed protocol.
    prescribed[:len(x)][good_x] = x[good_x]
    bad = np.flatnonzero(~np.isfinite(w))
    valid_count = int(bad[0]) if len(bad) else len(w)
    if np.isfinite(w[valid_count:]).any():
        raise ValueError('Non-contiguous observed force: internal invalid values cannot be omitted')
    if valid_count <= a+b+2:
        raise ValueError('No sufficiently resolved observed unloading interval')
    mu, k = float(inp['mu']), float(inp['k'])
    if not np.isclose(k, .1) or float(inp.get('n', 0)) != 0:
        raise ValueError('Outside fixed-ratio smooth SLS scope')
    group_values = [mu, k, *map(float, knots_x), abs(float(prot['rload'])),
                    abs(float(prot['runload'])), float(prot['tdwell'])]
    meta = dict(source=str(Path(path).resolve()), raw_sha256=raw_hash,
                source_id=raw_hash[:24], protocol_group=digest([round(v, 10) for v in group_values]),
                mu=mu, k=k, peak=float(prot['alphaload']), v_load=abs(float(prot['rload'])),
                v_unload=abs(float(prot['runload'])), dwell=float(prot['tdwell']),
                bem_seconds=float(out.get('simulationtime', 0)), native_count=expected,
                observed_count=valid_count, complete_force=valid_count == expected,
                t_load_end=float(knots_t[1]), t_dwell_end=float(knots_t[2]),
                t_end=float(t[-1]), max_indentation=float(np.max(prescribed)))
    if not (np.isfinite(list(v for v in meta.values() if isinstance(v, (int, float)))).all()):
        raise ValueError('Nonfinite native metadata')
    return dict(t=t, x=prescribed, w=w[:valid_count], intervals=intervals, meta=meta)


def resample(sample, n):
    """Phase-wise native-index cubic FMS mapping matching the original MATLAB convention.

    Force interpolation is bounded by observations; nodes beyond native support
    are assigned zero only as storage padding and have mask=0 in loss/metrics.
    """
    ts, xs, ws, masks = [], [], [], []
    observed = len(sample['w'])
    for sl, count in zip(phase_slices(sample['intervals']), SEGMENTS[n]):
        native_idx = np.arange(sl.start, sl.stop)
        grid = np.linspace(sl.start, sl.stop-1, count)
        ts.append(CubicSpline(native_idx, sample['t'][sl])(grid))
        xs.append(CubicSpline(native_idx, sample['x'][sl])(grid))
        force_idx = native_idx[native_idx < observed]
        if len(force_idx) < 2:
            raise ValueError('Insufficient force observations in a phase')
        mask = grid <= force_idx[-1] + 1e-10
        target = np.zeros(count)
        target[mask] = CubicSpline(force_idx, sample['w'][force_idx], extrapolate=False)(grid[mask])
        ws.append(target)
        masks.append(mask)
    result = np.stack([np.concatenate(ts), np.concatenate(xs), np.concatenate(ws), np.concatenate(masks)], axis=-1)
    if not np.isfinite(result).all() or np.any(np.diff(result[:, 0]) <= 0):
        raise ValueError('Invalid FMS mapping or repeated transition time')
    return result


def features(data, mu):
    t, x = data[..., 0], data[..., 1]
    dt = np.diff(t, axis=1)
    if np.any(dt <= 0):
        raise ValueError('Velocity requires positive physical time increments')
    v = np.zeros_like(t)
    v[:, 1:] = np.diff(x, axis=1) / dt
    v[:, 0] = v[:, 1]
    dv = np.diff(v, axis=1)
    threshold = np.std(dv, axis=1, keepdims=True)
    edge = np.zeros_like(t)
    edge[:, 1:] = (np.abs(dv) > threshold) & (threshold > 0)
    edge[:, 0] = edge[:, 1]
    seq = np.stack([symlog(symlog(t)), symlog(x), v, edge], axis=-1)
    return seq, symlog(np.asarray(mu))[:, None], symlog(data[..., 2]), data[..., 3]


def tabor_bands(mu):
    """Closest cumulative-population cuts; never split a tied Tabor value.

    Labels B1--B4 are input bands, deliberately distinct from error Q1--Q4.
    """
    rounded = np.round(np.asarray(mu), 12)
    values, counts = np.unique(rounded, return_counts=True)
    if len(values) < 4:
        raise ValueError('Four distinct Tabor values are required')
    cum = counts.cumsum()
    cut_indices = []
    for j in range(1, 4):
        lo = 0 if not cut_indices else cut_indices[-1]+1
        hi = len(values)-(4-j)
        options = np.arange(lo, hi)
        pick = int(options[np.argmin(abs(cum[options]-j*len(mu)/4))])
        cut_indices.append(pick)
    edges = np.array([(values[i]+values[i+1])/2 for i in cut_indices])
    labels = np.searchsorted(edges, rounded, side='right')
    bands = [dict(label=f'B{j+1}', count=int(sum(labels == j)),
                  mu_min=float(np.min(np.asarray(mu)[labels == j])),
                  mu_max=float(np.max(np.asarray(mu)[labels == j])),
                  role='gap interpolation' if j in (1, 2) else 'one-sided extrapolation') for j in range(4)]
    return labels, dict(cuts=edges.tolist(), bands=bands, definition='nearest cumulative sample quartiles; ties kept together')


def make_split(meta, holdout=None):
    groups = np.array([m['protocol_group'] for m in meta])
    all_idx = np.arange(len(meta))
    if holdout is None:
        tr, rem = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(all_idx, groups=groups))
        va_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=42).split(rem, groups=groups[rem]))
        va, te = rem[va_i], rem[te_i]
    else:
        te = np.flatnonzero(holdout)
        retained = np.flatnonzero(~np.asarray(holdout))
        tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=1/9, random_state=42).split(retained, groups=groups[retained]))
        tr, va = retained[tr_i], retained[va_i]
    result = dict(train=np.asarray(tr), val=np.asarray(va), test=np.asarray(te))
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if set(groups[result[a]]) & set(groups[result[b]]):
            raise ValueError('Protocol overlap across partitions')
    if len(set(np.concatenate(list(result.values())))) != len(meta):
        raise ValueError('Partition does not account for every eligible source')
    return result


def prepare(raw_root, output, limit=None):
    """Incrementally cache compact observations, then freeze eligible common population."""
    raw_root, output = Path(raw_root), Path(output)
    if (raw_root/'approved_files').is_dir():
        raw_root /= 'approved_files'
    files = sorted(raw_root.glob('*.mat'))
    if not files:
        raise FileNotFoundError(f'No approved MAT files at {raw_root}')
    if limit:
        indices = np.unique(np.linspace(0, len(files)-1, limit, dtype=int))
        files = [files[i] for i in indices]
    cache = output/'native'
    cache.mkdir(parents=True, exist_ok=True)
    code_hash = sha(__file__)
    records, rows, excluded = [], {n: [] for n in SEGMENTS}, []
    for i, path in enumerate(files):
        target = cache/(hashlib.sha256(path.name.encode()).hexdigest()[:24]+'.npz')
        stat = path.stat()
        stamp = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, loader_sha256=code_hash)
        try:
            cached = None
            if target.exists():
                with np.load(target, allow_pickle=False) as z:
                    saved = json.loads(str(z['metadata']))
                    if saved['stamp'] == stamp:
                        cached = {k: z[k] for k in z.files if k != 'metadata'}
            if cached is None:
                s = load_native(path)
                cached = dict(t=s['t'], x=s['x'], w=s['w'], intervals=s['intervals'])
                for n in SEGMENTS:
                    cached[f'fms{n}'] = resample(s, n)
                saved = dict(stamp=stamp, meta=s['meta'])
                save_npz(target, metadata=json.dumps(saved), **cached)
            m = saved['meta']
            if not (.2-1e-10 <= m['mu'] <= 3.2+1e-10 and m['t_end'] <= 300 and m['max_indentation'] <= 200):
                raise ValueError('Outside predeclared legacy time/indentation/Tabor eligibility filters')
            for n in SEGMENTS:
                start = sum(SEGMENTS[n][:2])
                if cached[f'fms{n}'][start:, 3].sum() < 3:
                    raise ValueError('Fewer than three observed unloading targets at an evaluated resolution')
            m = dict(m, cache=target.name)
            records.append(m)
            for n in SEGMENTS:
                rows[n].append(cached[f'fms{n}'])
        except (ValueError, KeyError, NotImplementedError, OSError) as exc:
            excluded.append(dict(source=str(path), reason=f'{type(exc).__name__}: {exc}'))
        if (i+1) % 100 == 0 or i == len(files)-1:
            print(f'[prepare] {i+1}/{len(files)}; eligible={len(records)}, excluded={len(excluded)}', flush=True)
    write_json(output/'excluded.json', excluded)
    if len(records) < 20:
        raise ValueError(f'Only {len(records)} eligible native records; inspect {output / "excluded.json"}')
    # Retain the most extensively observed realization for repeated physical protocols.
    best = {}
    for i, m in enumerate(records):
        key = m['protocol_group']
        if key not in best or (m['complete_force'], m['observed_count']) > (records[best[key]]['complete_force'], records[best[key]]['observed_count']):
            best[key] = i
    indices = sorted(best.values())
    duplicate_count = len(records)-len(indices)
    records = [records[i] for i in indices]
    bands, spec = tabor_bands([m['mu'] for m in records])
    for i, m in enumerate(records):
        m['band'] = f'B{bands[i]+1}'
    arrays = {f'fms{n}': np.asarray(rows[n])[indices] for n in SEGMENTS}
    arrays['bands'] = bands
    save_npz(output/'fms.npz', **arrays)
    manifest = dict(schema=SCHEMA, raw_root=str(raw_root.resolve()), loader_sha256=code_hash,
                    source_count=len(files), eligible_count=len(records), duplicate_count=duplicate_count,
                    excluded_count=len(excluded), smoke=bool(limit), band_spec=spec, records=records,
                    target='native tensile-positive W; manuscript force P=W',
                    tail_policy='unobserved force masked, prescribed inputs retained; no invented target tail')
    manifest['dataset_id'] = digest(manifest)
    write_json(output/'dataset.json', manifest)
    splits = {'random': make_split(records)}
    splits.update({f'B{j+1}': make_split(records, bands == j) for j in range(4)})
    save_npz(output/'splits.npz', **{f'{name}_{k}': v for name,s in splits.items() for k,v in s.items()})
    write_json(output/'split_manifest.json', dict(dataset_id=manifest['dataset_id'], seed=42,
               sets={name: {k: [records[i]['source_id'] for i in v] for k,v in s.items()} for name,s in splits.items()}))
    return manifest


def read_prepared(output):
    output = Path(output)
    manifest = json.loads((output/'dataset.json').read_text())
    with np.load(output/'fms.npz') as z:
        arrays = {n: z[f'fms{n}'] for n in SEGMENTS}
    with np.load(output/'splits.npz') as z:
        splits = {name: {k:z[f'{name}_{k}'] for k in ('train','val','test')} for name in ('random','B1','B2','B3','B4')}
    return manifest, arrays, splits
