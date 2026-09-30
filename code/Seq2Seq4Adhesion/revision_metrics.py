"""Shared metrics on native observed BEM support, with explicit force convention."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from revision_data import symlog, SEGMENTS

AREA_EPS = 1e-8
FORCE_EPS = 1e-8


def dtw_batch(a, b):
    """Exact squared-cost DTW, diagonal-first tie breaking, normalized by path length.

    Vectorized over trajectories and antidiagonals; no external approximate DTW.
    Input lengths are equal here and comparisons are in unstandardized symlog W.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('DTW requires aligned finite two-dimensional arrays')
    batch, length = a.shape
    d = np.full((batch, length+1, length+1), np.inf)
    steps = np.zeros_like(d, dtype=np.int32)
    d[:, 0, 0] = 0
    for diagonal in range(2, 2*length+1):
        i = np.arange(max(1, diagonal-length), min(length, diagonal-1)+1)
        j = diagonal-i
        candidates = np.stack([d[:, i-1, j-1], d[:, i-1, j], d[:, i, j-1]], axis=-1)
        which = np.argmin(candidates, axis=-1)[..., None]
        lens = np.stack([steps[:, i-1, j-1], steps[:, i-1, j], steps[:, i, j-1]], axis=-1)
        d[:, i, j] = (a[:, i-1]-b[:, j-1])**2 + np.take_along_axis(candidates, which, -1)[..., 0]
        steps[:, i, j] = np.take_along_axis(lens, which, -1)[..., 0]+1
    return np.sqrt(d[:, -1, -1]/steps[:, -1, -1])


def fms_metrics(fms, predicted_w, n):
    """Table 2 metrics evaluated on the observed FMS target points."""
    fms, pred = np.asarray(fms), np.asarray(predicted_w)
    if fms.shape != (n, 4) or pred.shape != (n,) or not np.isfinite(pred).all():
        raise ValueError('FMS metric arrays must be finite and aligned')
    seen = fms[:, 3].astype(bool)
    unload_start = n-SEGMENTS[n][2]
    unload = seen & (np.arange(n) >= unload_start)
    if seen.sum() < 2 or unload.sum() < 2:
        raise ValueError('Insufficient observed FMS support')
    x, truth = fms[:, 1], fms[:, 2]
    true_index = np.flatnonzero(unload)[np.argmax(truth[unload])]
    pred_index = np.flatnonzero(unload)[np.argmax(pred[unload])]
    true_peak, pred_peak = truth[true_index], pred[pred_index]
    peak_error = abs(pred_peak-true_peak)
    peak_percent = 100*peak_error/abs(true_peak) if abs(true_peak) > FORCE_EPS else np.nan
    true_log, pred_log = symlog(truth[seen]), symlog(pred[seen])
    complete = bool(seen.all())
    true_area = abs(float(np.trapezoid(truth, x))) if complete else np.nan
    pred_area = abs(float(np.trapezoid(pred, x))) if complete else np.nan
    area_error = abs(pred_area-true_area) if complete else np.nan
    area_percent = 100*area_error/true_area if complete and true_area > AREA_EPS else np.nan
    return dict(
        fms_symlog_mse=float(np.mean((pred_log-true_log)**2)),
        fms_dtw_rmse=float(dtw_batch(true_log[None, :], pred_log[None, :])[0]),
        fms_po_abs=float(peak_error),
        fms_po_pct=float(peak_percent),
        fms_hysteresis_abs=float(area_error),
        fms_hysteresis_pct=float(area_percent),
        fms_complete_loop=complete,
        fms_evaluation_count=int(seen.sum()),
    )


def physical_metrics(t, x, native_w, predicted_w, meta, support_end=None):
    p, pred = np.asarray(native_w), np.asarray(predicted_w)
    t, x = np.asarray(t), np.asarray(x)
    if not (len(p) == len(pred) == len(t) == len(x)) or not np.isfinite(pred).all():
        raise ValueError('Metric arrays must be finite and aligned')
    unload = t >= meta['t_dwell_end']
    dwell = (t >= meta['t_load_end']) & (t <= meta['t_dwell_end'])
    valid = np.ones(len(t), bool) if support_end is None else t <= support_end+1e-10
    if sum(unload & valid) < 2:
        raise ValueError('Insufficient common unloading support')
    ui = np.flatnonzero(unload)
    pi = ui[np.argmax(p[ui])]
    ui_valid = np.flatnonzero(unload & valid)
    ppi = ui_valid[np.argmax(pred[ui_valid])]
    duration = meta['t_end']-meta['t_dwell_end']
    event_supported = bool(valid[pi])
    err = pred-p
    tv, xv, pv, qv = t[valid], x[valid], p[valid], pred[valid]
    force_abs = abs(pred[ppi]-p[pi]) if event_supported else np.nan
    force_pct = 100*force_abs/abs(p[pi]) if event_supported and abs(p[pi]) > FORCE_EPS else np.nan
    work, work_pred = np.trapezoid(pv, xv), np.trapezoid(qv, xv)
    complete = meta['complete_force'] and valid[-1]
    event = (abs(t-t[pi]) <= .05*duration) & valid
    relaxation = dwell & valid
    dv = np.flatnonzero(relaxation)
    mse = np.mean((symlog(native_w[valid])-symlog(predicted_w[valid]))**2)
    weighted = np.sqrt(np.trapezoid(err[valid]**2, tv)/(tv[-1]-tv[0]))
    out = dict(native_symlog_mse=float(mse), force_rmse=float(np.sqrt(np.mean(err[valid]**2))),
               time_weighted_rmse=float(weighted), po_abs=float(force_abs), po_pct=float(force_pct),
               po_time_abs=float(abs(t[ppi]-t[pi])) if event_supported else np.nan,
               po_time_pct=100*float(abs(t[ppi]-t[pi]))/duration if event_supported else np.nan,
               po_reference=float(p[pi]), po_time_reference=float(t[pi]),
               po_supported=event_supported, po_at_observed_boundary=bool(pi==ui[-1]), complete_loop=bool(complete),
               hysteresis_abs=float(abs(abs(work_pred)-abs(work))) if complete else np.nan,
               hysteresis_pct=float(100*abs(abs(work_pred)-abs(work))/abs(work)) if complete and abs(work)>AREA_EPS else np.nan,
               observed_work_abs=float(abs(work_pred-work)),
               near_po_rmse=float(np.sqrt(np.mean(err[event]**2))) if event.any() else np.nan,
               near_po_max_abs=float(np.max(abs(err[event]))) if event.any() else np.nan,
               dwell_rmse=float(np.sqrt(np.mean(err[relaxation]**2))) if relaxation.any() else np.nan,
               dwell_change_abs=float(abs((pred[dv[-1]]-pred[dv[0]])-(p[dv[-1]]-p[dv[0]]))) if len(dv)>1 else np.nan,
               native_evaluation_count=int(valid.sum()))
    return out


def evaluate(pred_w, indices, data, manifest, prepared, n, run_id, oracle=False):
    """All models use identical native observations; FMS oracle support is reported."""
    result, dtw_true, dtw_pred = [], [], []
    for prediction, index in zip(pred_w, indices):
        record = manifest['records'][int(index)]
        with np.load(Path(prepared)/'native'/record['cache']) as native:
            t = native['t'][:len(native['w'])]
            x, truth = native['x'][:len(t)], native['w']
        fms = data[int(index)]
        seen = fms[:, 3].astype(bool)
        support_end = float(fms[seen, 0][-1]) if oracle else None
        used = seen if oracle else np.ones(n, bool)
        pred_on_native = np.interp(t, fms[used, 0], prediction[used])
        metrics = physical_metrics(t, x, truth, pred_on_native, record, support_end)
        # Native-grid DTW is prohibitively resolution-dependent: evaluate on a fixed
        # 120-node physical-time comparison grid over observed support for every N.
        hi = min(t[-1], support_end) if oracle else t[-1]
        grid = np.linspace(t[0], hi, 120)
        dtw_true.append(symlog(np.interp(grid,t,truth)))
        dtw_pred.append(symlog(np.interp(grid,t,pred_on_native)))
        metrics.update(fms_metrics(fms, prediction, n),
                   source_id=record['source_id'], run_id=run_id, band=record['band'],
                       mu=record['mu'], v_load=record['v_load'], v_unload=record['v_unload'],
                       dwell=record['dwell'], peak=record['peak'], n_steps=n,
                       oracle=oracle, bem_seconds=record['bem_seconds'])
        result.append(metrics)
    frame = pd.DataFrame(result)
    values = []
    for start in range(0,len(frame),64):
        values.extend(dtw_batch(np.asarray(dtw_true[start:start+64]), np.asarray(dtw_pred[start:start+64])))
    frame['dtw_rmse'] = values
    return frame


def subsets(frame):
    return {'all':np.ones(len(frame),bool), 'high_mu':frame.mu>=2.45,
            'fast_unload':frame.v_unload>=100,
            'high_mu_fast_unload':(frame.mu>=2.45)&(frame.v_unload>=100),
            'slow_load':frame.v_load<=1, 'fast_load':frame.v_load>=100,
            'slow_unload':frame.v_unload<=1}


def summarize(frame):
    names = ['fms_symlog_mse','fms_dtw_rmse','fms_po_pct','fms_hysteresis_pct',
             'native_symlog_mse','dtw_rmse','po_pct','po_time_pct','hysteresis_pct',
             'near_po_rmse','dwell_rmse','observed_work_abs','time_weighted_rmse']
    rows = []
    for label, mask in subsets(frame).items():
        sub = frame.loc[mask]
        row = dict(subset=label, count=len(sub))
        for name in names:
            val = sub[name].dropna().to_numpy()
            row[name+'_count'] = len(val)
            for stat, fn in [('mean',np.mean),('median',np.median),('p90',lambda a:np.quantile(a,.9))]:
                row[name+'_'+stat] = float(fn(val)) if len(val) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
