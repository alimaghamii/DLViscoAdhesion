"""Four new appendix fits: M1/M4 seed 1343, and M1 B3/B4 seed 1337.

Fresh initialization, frozen original data/splits, max 600 epochs with validation
early stopping. Repeating the command resumes this separate four-fit campaign.
"""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from continue_appendix_training import (
    DEFAULT_SOURCE, HERE, ROOT, POLICY as CONTINUATION_POLICY,
    read, environment, make_callbacks, latest_recovery, checked_state, replay_stopping,
)

DEFAULT_OUTPUT = ROOT / 'results/revision/R1_additional600'
POLICY = dict(CONTINUATION_POLICY, initial_epoch=0, initialization='fresh', initial_learning_rate=1e-4)


def expected_jobs():
    specs = [dict(name=name, n=120, split='random', ablation='full', seed=1343)
             for name in ('M1-concat', 'M4-concat')]
    specs += [dict(name='M1-concat', n=120, split=band, ablation='full', seed=1337)
              for band in ('B3', 'B4')]
    return {f'{s["name"]}_N{s["n"]}_{s["split"]}_{s["ablation"]}_s{s["seed"]}': s for s in specs}


def verify_source(source, check_models=False):
    import numpy as np
    from revision_data import sha, digest
    saved = read(source / 'campaign.json')['settings']
    for name in ('revision_models.py', 'revision_data.py'):
        if sha(HERE / name) != saved['code'][name]:
            raise ValueError(f'Training/data code differs from original appendix: {name}')
    hashes = read(source / 'parallel_data_identity.json')
    for name, value in hashes.items():
        if sha(source / 'data' / name) != value:
            raise ValueError(f'Frozen data changed: {name}')
    manifest = read(source / 'data/dataset.json')
    payload = dict(manifest)
    dataset_id = payload.pop('dataset_id')
    if dataset_id != saved['dataset_id'] or digest(payload) != dataset_id:
        raise ValueError('Dataset identity mismatch')
    if manifest['smoke']:
        raise ValueError('The new campaign requires the full production dataset')
    records = manifest['records']
    mu = np.array([r['mu'] for r in records])
    groups = np.array([r['protocol_group'] for r in records])
    bands = np.array([r['band'] for r in records])
    summaries = {}
    with np.load(source / 'data/splits.npz') as archive:
        for split in ('random', 'B3', 'B4'):
            idx = {key: archive[f'{split}_{key}'] for key in ('train', 'val', 'test')}
            combined = np.concatenate(list(idx.values()))
            if any(len(a) == 0 for a in idx.values()) or not np.array_equal(np.sort(combined), np.arange(len(mu))):
                raise ValueError(f'Invalid partition: {split}')
            for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
                if set(groups[idx[a]]) & set(groups[idx[b]]):
                    raise ValueError(f'Protocol leakage: {split}/{a}/{b}')
            retained = np.concatenate([idx['train'], idx['val']])
            if split != 'random':
                if not np.array_equal(np.sort(idx['test']), np.flatnonzero(bands == split)):
                    raise ValueError(f'Holdout does not match the frozen {split} band')
                if set(mu[idx['test']]) & set(mu[retained]):
                    raise ValueError(f'Held-out Tabor values leaked into training/validation: {split}')
            if split == 'B3' and not (mu[idx['train']].min() < mu[idx['test']].min()
                                     and mu[idx['test']].max() < mu[idx['train']].max()):
                raise ValueError('B3 is not an interior interpolation holdout')
            if split == 'B4' and not mu[idx['test']].min() > mu[retained].max():
                raise ValueError('B4 is not an upper-range extrapolation holdout')
            summaries[split] = dict(counts={k: len(v) for k, v in idx.items()},
                                   test_mu_range=[float(mu[idx['test']].min()), float(mu[idx['test']].max())])
    for record in records:
        if not (source / 'data/native' / record['cache']).is_file():
            raise ValueError(f'Missing native evaluation data: {record["cache"]}')
    if check_models:
        from revision_models import reset, build
        for name in ('M1-concat', 'M4-concat'):
            reset(1343)
            model = build(name, 120)
            if int(model.optimizer.iterations.numpy()) != 0:
                raise ValueError('New model already has optimizer steps')
            print(f'[verified model] {name}: fresh weights, {model.count_params()} parameters', flush=True)
    for run_id, spec in expected_jobs().items():
        detail = summaries[spec['split']]
        print(f'[verified] {run_id}: from epoch 1, max 600, train/val/test={detail["counts"]}', flush=True)
    return dict(source=str(source), dataset_id=dataset_id, data_hashes=hashes,
                policy=POLICY, jobs=expected_jobs(), split_summary=summaries,
                evaluation_policy='Validation-selected model; native-reference and Table 2 FMS test metrics',
                code={name: sha(HERE / name) for name in (
                    Path(__file__).name, 'continue_appendix_training.py', 'revision_models.py',
                    'revision_data.py', 'revision_metrics.py', 'run_revision.py',
                    'recompute_table2_appendix_metrics.py')})


def fit_job(folder, spec, inputs, target, indices):
    """Fresh fit or recovery; returns the best checkpoint and complete epoch history."""
    import tensorflow as tf
    from revision_models import reset, build
    from revision_data import write_json
    reset(spec['seed'])
    if list(folder.glob('attempt-*/recovery.json')):
        pointer, state = latest_recovery(folder)
        model = tf.keras.models.load_model(pointer.parent / state['model'])
        best_source = pointer.parent / state['best_model']
    else:
        pointer, best_source = None, None
        model = build(spec['name'], spec['n'])
        state = dict(epoch=0, history=[], elapsed_seconds=0.,
                     callbacks=dict(lr_best=None, lr_wait=0, cooldown_counter=0))
    if not 0 <= state['epoch'] <= 600:
        raise ValueError('Recovery epoch is outside this campaign budget')
    stopping = replay_stopping(state['history'])
    if state['epoch'] == 600 or stopping['wait'] >= 30:
        return best_source, state, pointer.parent
    attempt = folder / f'attempt-{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:6]}'
    (attempt / 'recovery').mkdir(parents=True)
    initial_best = None
    if best_source:
        initial_best = attempt / 'recovery/initial_best.keras'
        shutil.copy2(best_source, initial_best)
    write_json(attempt / 'initialization.json', dict(seed=spec['seed'], restored_epoch=state['epoch'],
               source_pointer=str(pointer) if pointer else None, policy=POLICY,
               stochastic_resume='Interrupted fits restore model, optimizer and callbacks; historical shuffle/dropout RNG is not archived.'))
    choose = lambda key: [x[indices[key]] for x in inputs]
    print(f'[fit] {folder.name}: next epoch {state["epoch"] + 1}/600, ES wait={stopping["wait"]}/30', flush=True)
    model.fit(choose('train'), target[indices['train']],
              validation_data=(choose('val'), target[indices['val']]),
              initial_epoch=state['epoch'], epochs=600, batch_size=8, shuffle=True,
              callbacks=make_callbacks(tf, attempt, state, initial_best), verbose=0)
    state = checked_state(attempt / 'recovery.json')
    return attempt / state['best_model'], state, attempt


def worker(output, run_id):
    import numpy as np
    import pandas as pd
    import joblib
    import tensorflow as tf
    from revision_data import read_prepared, sha, write_json, save_npz, symlog
    from revision_models import fit_scalers, prepare_inputs, prediction
    from run_revision import Campaign, lock
    from recompute_table2_appendix_metrics import table2_metrics, trajectory_summary
    config = read(output / 'campaign.json')
    if config['jobs'] != expected_jobs() or config['policy'] != POLICY:
        raise ValueError('This worker requires the separate four-fit campaign')
    for name, value in config['code'].items():
        if sha(HERE / name) != value:
            raise ValueError(f'Campaign code changed: {name}')
    spec = config['jobs'][run_id]
    folder = output / 'jobs' / run_id
    with lock(folder):
        complete = folder / 'complete.json'
        if complete.exists():
            for name, value in read(complete)['hashes'].items():
                if sha(folder / name) != value:
                    raise ValueError(f'Completed artifact changed: {folder / name}')
            print(f'[skip] {run_id}: already complete', flush=True)
            return
        prepared = Path(config['source']) / 'data'
        manifest, data, splits = read_prepared(prepared)
        mu = np.array([r['mu'] for r in manifest['records']])
        indices = splits[spec['split']]
        scaler_path = folder / 'scalers.joblib'
        if list(folder.glob('attempt-*/recovery.json')):
            if sha(scaler_path) != read(folder / 'scaler_identity.json')['sha256']:
                raise ValueError('Training scaler changed since the checkpoint')
            scalers = joblib.load(scaler_path)
        else:
            scalers = fit_scalers(data[120], mu, indices['train'])
            temporary = folder / 'scalers.tmp'
            joblib.dump(scalers, temporary)
            os.replace(temporary, scaler_path)
            write_json(folder / 'scaler_identity.json', dict(sha256=sha(scaler_path)))
        inputs, target = prepare_inputs(data[120], mu, scalers)
        best, state, attempt = fit_job(folder, spec, inputs, target, indices)
        model = tf.keras.models.load_model(best)
        shutil.copy2(best, folder / 'best.keras')
        write_json(folder / 'history.json', state['history'])
        val = prediction(model, [x[indices['val']] for x in inputs], scalers)
        save_npz(folder / 'validation_predictions.npz', indices=indices['val'], w=val)
        mask = data[120][indices['val'], :, 3].astype(bool)
        error = (symlog(val) - symlog(data[120][indices['val'], :, 2])) ** 2
        stopping = replay_stopping(state['history'])
        result = dict(spec, run_id=run_id, epochs=state['epoch'], best_epoch=stopping['best_epoch'],
                      stopped_early=stopping['wait'] >= 30, initialization='fresh',
                      initial_epoch=0, fit_seconds=state['elapsed_seconds'],
                      attempt=str(attempt.relative_to(output)),
                      validation_mse=float(np.mean(np.sum(error * mask, axis=1) / mask.sum(axis=1))),
                      parameters=model.count_params(), model_bytes=(folder / 'best.keras').stat().st_size)
        evaluation = Campaign.__new__(Campaign)
        evaluation.jobs, evaluation.prepared = output / 'jobs', prepared
        evaluation.manifest, evaluation.data, evaluation.splits, evaluation.mu = manifest, data, splits, mu
        (folder / 'test_complete.json').unlink(missing_ok=True)
        Campaign.test(evaluation, result)
        with np.load(folder / 'test_predictions.npz') as predictions:
            frame = table2_metrics(data[120][predictions['indices']], predictions['w'])
        frame.to_csv(folder / 'test_table2_metrics.csv', index=False)
        pd.DataFrame([trajectory_summary(frame)]).to_csv(folder / 'test_table2_summary.csv', index=False)
        files = ['best.keras', 'scalers.joblib', 'history.json', 'validation_predictions.npz',
                 'test_predictions.npz', 'test_metrics.csv', 'test_summary.csv',
                 'test_table2_metrics.csv', 'test_table2_summary.csv']
        result['hashes'] = {name: sha(folder / name) for name in files}
        write_json(complete, result)
        print(f'[complete] {run_id}: stopped at {state["epoch"]}, selected epoch {stopping["best_epoch"]}', flush=True)


def run_workers(output, workers, threads):
    """One process per fit, with persistent per-job logs echoed to the terminal."""
    pending, active = deque(expected_jobs()), []
    logs = output / 'logs'
    logs.mkdir(exist_ok=True)

    def show(item):
        with item['path'].open(encoding='utf-8', errors='replace') as reader:
            reader.seek(item['offset'])
            text = reader.read()
            item['offset'] = reader.tell()
        if text:
            print(text, end='', flush=True)

    try:
        while pending or active:
            while pending and len(active) < workers:
                run_id = pending.popleft()
                path = logs / f'{run_id}.log'
                stream = path.open('ab')
                offset = stream.tell()
                try:
                    process = subprocess.Popen([
                        sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--output', str(output),
                        '--worker', run_id, '--worker-threads', str(threads)],
                        env=environment(threads), stdout=stream, stderr=subprocess.STDOUT)
                except BaseException:
                    stream.close()
                    raise
                active.append(dict(run_id=run_id, process=process, stream=stream, path=path, offset=offset))
            for item in list(active):
                show(item)
                code = item['process'].poll()
                if code is not None:
                    show(item)
                    item['stream'].close()
                    active.remove(item)
                    if code:
                        raise RuntimeError(f'{item["run_id"]} failed (exit {code}); inspect {item["path"]} and rerun the same command')
            time.sleep(.5)
    finally:
        for item in active:
            if item['process'].poll() is None:
                item['process'].terminate()
        for item in active:
            item['process'].wait()
            item['stream'].close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--worker-threads', type=int, default=4)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--check-models', action='store_true', help='Also construct fresh models without training')
    parser.add_argument('--worker', choices=list(expected_jobs()), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.worker_threads < 1:
        parser.error('workers and worker-threads must be positive')
    os.environ.update(environment(args.worker_threads))
    source, output = args.source.resolve(), args.output.resolve()
    if args.worker:
        worker(output, args.worker)
        return
    if output.is_relative_to(source) or source.is_relative_to(output):
        parser.error('Source and output directories must be separate, neither containing the other')
    config = verify_source(source, check_models=args.check_models)
    if args.verify_only:
        print(f'PASS: four fresh fits ready; no training started. Destination: {output}')
        return
    from revision_data import write_json, sha
    from run_revision import lock
    with lock(output):
        path = output / 'campaign.json'
        if path.exists():
            if read(path) != config:
                raise ValueError('Source, code or policy changed; use a new output directory')
        else:
            if any(p.name != '.run.lock' for p in output.iterdir()):
                raise ValueError('Refusing to initialize a nonempty output directory')
            write_json(path, config)
        run_workers(output, args.workers, args.worker_threads)
        runs = [read(output / 'jobs' / name / 'complete.json') for name in expected_jobs()]
        write_json(output / 'run_inventory.json', runs)
        write_json(output / 'COMPLETE.json', dict(neural_runs=4, campaign_sha256=sha(path),
                   completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        print(f'All four new fits and their test metrics are complete: {output}', flush=True)


if __name__ == '__main__':
    main()
