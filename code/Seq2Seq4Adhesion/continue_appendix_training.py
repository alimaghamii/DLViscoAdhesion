"""Continue the eleven archived appendix neural fits from epoch 150 to at most 600.

Source artifacts are read-only. Run --verify-only --load-checkpoints first if desired.
Repeating the training command resumes this separate campaign after interruption.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_SOURCE = ROOT / 'results/revision/R1_budget150'
DEFAULT_OUTPUT = ROOT / 'results/revision/R1_continue600'
POLICY = dict(initial_epoch=150, epochs=600, batch=8, monitor='val_loss',
              early_stopping_patience=30, early_stopping_min_delta=0.,
              lr_factor=.5, lr_patience=20, lr_min_delta=1e-4, min_lr=1e-7)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def environment(threads):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2', TF_ENABLE_ONEDNN_OPTS='0',
               TF_NUM_INTRAOP_THREADS=str(threads), TF_NUM_INTEROP_THREADS='1',
               OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONHASHSEED='1337', PYTHONDONTWRITEBYTECODE='1')
    return env


def expected_jobs():
    specs = [dict(name=name, n=120, split='random', ablation='full', seed=seed)
             for name in ('M1-concat', 'M4-concat') for seed in (1337, 1339, 1341)]
    specs += [dict(name='M1-concat', n=120, split=split, ablation='full', seed=1337)
              for split in ('B1', 'B2')]
    specs += [dict(name='M1-concat', n=n, split='random', ablation='full', seed=1337)
              for n in (90, 150)]
    specs += [dict(name='M1-concat', n=120, split='random', ablation='no_edge', seed=1337)]
    return {f'{s["name"]}_N{s["n"]}_{s["split"]}_{s["ablation"]}_s{s["seed"]}': s for s in specs}


def replay_stopping(history):
    best, best_epoch, wait, first_stop = float('inf'), 0, 0, None
    for epoch, row in enumerate(history, 1):
        if row['epoch'] != epoch:
            raise ValueError('History must contain consecutive epochs starting at 1')
        value = float(row['val_loss'])
        if not math.isfinite(value):
            raise ValueError('Non-finite validation history')
        if value < best:
            best, best_epoch, wait = value, epoch, 0
        else:
            wait += 1
        if wait >= POLICY['early_stopping_patience'] and first_stop is None:
            first_stop = epoch
    return dict(best=best, best_epoch=best_epoch, wait=wait, first_stop=first_stop)


def checked_state(pointer):
    from revision_data import sha
    state = read(pointer)
    base = pointer.parent.resolve()
    for key in ('model', 'best_model'):
        path = (base / state[key]).resolve()
        if not path.is_relative_to(base) or sha(path) != state[key + '_sha256']:
            raise ValueError(f'Invalid recovery artifact: {path}')
    if len(state['history']) != state['epoch']:
        raise ValueError(f'Checkpoint/history length mismatch: {pointer}')
    replay_stopping(state['history'])
    return state


def latest_recovery(folder):
    candidates = []
    for pointer in folder.glob('attempt-*/recovery.json'):
        try:
            state = checked_state(pointer)
        except (OSError, ValueError, KeyError):
            pointer = pointer.with_name('recovery_previous.json')
            state = checked_state(pointer)
        candidates.append((state['epoch'], pointer.stat().st_mtime_ns, pointer, state))
    if not candidates:
        raise ValueError(f'No verified recovery checkpoint in {folder}')
    _, _, pointer, state = max(candidates, key=lambda item: item[:2])
    return pointer, state


def verify_source(source, load=False):
    from revision_data import sha, digest
    campaign = read(source / 'campaign.json')
    settings = campaign['settings']
    if (settings['epochs'], settings['batch'], settings.get('training_policy')) != (
            150, 8, 'fixed_epochs_no_early_stopping'):
        raise ValueError('Expected the original fixed-150 appendix campaign')
    # Training/data code must match exactly. Current evaluation adds the paper's
    # FMS metrics to the unchanged native-reference metrics; fingerprint it below.
    for name in ('revision_models.py', 'revision_data.py'):
        if sha(HERE / name) != settings['code'][name]:
            raise ValueError(f'Scientific implementation differs from source: {name}')
    data_hashes = read(source / 'parallel_data_identity.json')
    for name, value in data_hashes.items():
        if sha(source / 'data' / name) != value:
            raise ValueError(f'Frozen dataset changed: {name}')
    manifest = read(source / 'data/dataset.json')
    payload = dict(manifest)
    dataset_id = payload.pop('dataset_id')
    if digest(payload) != dataset_id or dataset_id != settings['dataset_id']:
        raise ValueError('Dataset identity mismatch')
    jobs = {}
    for run_id, spec in expected_jobs().items():
        folder = source / 'jobs' / run_id
        done = read(folder / 'complete.json')
        if done['epochs'] != 150 or any(done[k] != v for k, v in spec.items()):
            raise ValueError(f'Unexpected completed run: {run_id}')
        for name, value in done['hashes'].items():
            if sha(folder / name) != value:
                raise ValueError(f'Completed artifact changed: {run_id}/{name}')
        pointer, state = latest_recovery(folder)
        stopping = replay_stopping(state['history'])
        if state['epoch'] != 150 or stopping['first_stop'] is not None:
            raise ValueError(f'{run_id}: cannot apply the requested stopping policy to this history')
        if state['history'] != read(folder / 'history.json'):
            raise ValueError(f'Final history differs from recovery: {run_id}')
        if load:
            import tensorflow as tf
            import revision_models  # Registers the archived masked loss.
            import numpy as np
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(pointer.parent / state['model'])
            with np.load(source / 'data/splits.npz') as splits:
                steps = (len(splits[spec['split'] + '_train']) + 7) // 8
            if int(model.optimizer.iterations.numpy()) != 150 * steps:
                raise ValueError(f'Optimizer epoch mismatch: {run_id}')
            if not np.isclose(float(model.optimizer.learning_rate.numpy()),
                              state['history'][-1]['learning_rate'], rtol=1e-6, atol=0):
                raise ValueError(f'Optimizer learning-rate mismatch: {run_id}')
            del model
        jobs[run_id] = dict(spec=spec, pointer=str(pointer), pointer_sha256=sha(pointer),
                            model_sha256=state['model_sha256'],
                            best_model_sha256=state['best_model_sha256'],
                            scaler_sha256=sha(folder / 'scalers.joblib'), stopping=stopping)
        print(f'[verified] {run_id}: epoch 150, best={stopping["best_epoch"]}, '
              f'ES wait={stopping["wait"]}/30' + ('; model/optimizer loaded' if load else ''), flush=True)
    return dict(source=str(source), dataset_id=dataset_id, data_hashes=data_hashes,
                policy=POLICY, jobs=jobs,
                evaluation_policy='Current native-reference and Table 2 FMS metrics; no test-based model selection',
                code={name: sha(HERE / name) for name in (
                    Path(__file__).name, 'revision_models.py', 'revision_data.py',
                    'revision_metrics.py', 'run_revision.py', 'recompute_table2_appendix_metrics.py')})


def make_callbacks(tf, attempt, initial_state, initial_best):
    """Persist full optimizer checkpoints after LR updates and stopping decisions."""
    from revision_data import sha, write_json
    lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', mode='min', factor=.5, patience=20, min_delta=1e-4, min_lr=1e-7)

    class Recovery(tf.keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.rows = list(initial_state['history'])
            self.stopping = replay_stopping(self.rows)
            self.best_path = initial_best
            self.start = time.perf_counter()
            self.offset = initial_state['elapsed_seconds']
            saved = initial_state['callbacks']
            # LR's on_train_begin runs first and resets its counters.
            lr.best, lr.wait = saved['lr_best'], saved['lr_wait']
            lr.cooldown_counter = saved['cooldown_counter']

        def on_epoch_end(self, epoch, logs=None):
            loss, val = float(logs['loss']), float(logs['val_loss'])
            if not all(map(math.isfinite, (loss, val))):
                raise FloatingPointError('Non-finite loss; previous recovery checkpoint retained')
            row = dict(epoch=epoch + 1, loss=loss, val_loss=val,
                       learning_rate=float(self.model.optimizer.learning_rate.numpy()),
                       elapsed_seconds=self.offset + time.perf_counter() - self.start)
            self.rows.append(row)
            self.stopping = replay_stopping(self.rows)
            stopped = self.stopping['wait'] >= POLICY['early_stopping_patience']
            if stopped:
                self.model.stop_training = True
            snapshots = attempt / 'recovery'
            temporary = snapshots / f'temporary-{uuid.uuid4().hex}.keras'
            self.model.save(temporary)
            checkpoint = snapshots / f'epoch-{epoch + 1:05d}.keras'
            os.replace(temporary, checkpoint)
            if self.stopping['best_epoch'] == epoch + 1:
                self.best_path = checkpoint
            state = dict(epoch=epoch + 1, history=self.rows, elapsed_seconds=row['elapsed_seconds'],
                         model=str(checkpoint.relative_to(attempt)), model_sha256=sha(checkpoint),
                         best_model=str(self.best_path.relative_to(attempt)), best_model_sha256=sha(self.best_path),
                         stopped_early=stopped,
                         callbacks=dict(best=self.stopping['best'], best_epoch=self.stopping['best_epoch'],
                                        wait=self.stopping['wait'], lr_best=float(lr.best), lr_wait=lr.wait,
                                        cooldown_counter=lr.cooldown_counter))
            pointer = attempt / 'recovery.json'
            previous = read(pointer) if pointer.exists() else None
            if previous:
                write_json(attempt / 'recovery_previous.json', previous)
            write_json(pointer, state)
            write_json(attempt / 'history.json', self.rows)
            keep = {checkpoint.resolve(), self.best_path.resolve()}
            if previous:
                keep.update((attempt / previous[k]).resolve() for k in ('model', 'best_model'))
            for path in snapshots.glob('*.keras'):
                if path.resolve().parent != snapshots.resolve():
                    raise ValueError('Unexpected snapshot path')
                if path.resolve() not in keep:
                    path.unlink()
            print(f'[{attempt.parent.name}] epoch {epoch + 1}/600: val={val:.6g}, '
                  f'best={self.stopping["best_epoch"]}, ES={self.stopping["wait"]}/30, '
                  f'lr={row["learning_rate"]:.3g}' + ('; EARLY STOP' if stopped else ''), flush=True)

    return [lr, Recovery()]


def worker(output, run_id):
    import numpy as np
    import joblib
    import tensorflow as tf
    from revision_models import reset, prepare_inputs, prediction
    from revision_data import read_prepared, sha, write_json, save_npz, symlog
    from run_revision import Campaign, lock
    from recompute_table2_appendix_metrics import table2_metrics, trajectory_summary
    config = read(output / 'campaign.json')
    source = Path(config['source'])
    entry = config['jobs'][run_id]
    spec = entry['spec']
    folder = output / 'jobs' / run_id
    with lock(folder):
        done_path = folder / 'complete.json'
        if done_path.exists():
            done = read(done_path)
            for name, value in done['hashes'].items():
                if sha(folder / name) != value:
                    raise ValueError(f'Changed completed output: {folder / name}')
            print(f'[skip] {run_id}: already completed', flush=True)
            return
        pointer = Path(entry['pointer'])
        if sha(pointer) != entry['pointer_sha256']:
            raise ValueError('Source recovery pointer changed')
        if list(folder.glob('attempt-*/recovery.json')):
            pointer, state = latest_recovery(folder)
        else:
            state = checked_state(pointer)
        if not 150 <= state['epoch'] <= 600:
            raise ValueError('Recovery epoch outside continuation budget')
        reset(spec['seed'])
        prepared = source / 'data'
        manifest, data, splits = read_prepared(prepared)
        mu = np.asarray([record['mu'] for record in manifest['records']])
        source_scaler = source / 'jobs' / run_id / 'scalers.joblib'
        if sha(source_scaler) != entry['scaler_sha256']:
            raise ValueError('Source scaler changed')
        scalers = joblib.load(source_scaler)
        inputs, target = prepare_inputs(data[spec['n']], mu, scalers, spec['ablation'])
        indices = splits[spec['split']]
        choose = lambda key: [x[indices[key]] for x in inputs]
        model = tf.keras.models.load_model(pointer.parent / state['model'])
        attempt = folder / f'attempt-{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:6]}'
        (attempt / 'recovery').mkdir(parents=True)
        best_path = attempt / 'recovery/initial_best.keras'
        shutil.copy2(pointer.parent / state['best_model'], best_path)
        write_json(attempt / 'continuation.json', dict(source_pointer=str(pointer),
                   restored_epoch=state['epoch'], policy=POLICY,
                   stochastic_resume='Historical shuffle/dropout RNG stream was not archived; bitwise equivalence is not claimed.'))
        stopping = replay_stopping(state['history'])
        print(f'[continue] {run_id}: epoch {state["epoch"]} -> max 600; ES wait={stopping["wait"]}/30', flush=True)
        if state['epoch'] < 600 and stopping['wait'] < 30:
            callbacks = make_callbacks(tf, attempt, state, best_path)
            model.fit(choose('train'), target[indices['train']],
                      validation_data=(choose('val'), target[indices['val']]),
                      initial_epoch=state['epoch'], epochs=600, batch_size=8, shuffle=True,
                      callbacks=callbacks, verbose=0)
            pointer = attempt / 'recovery.json'
            state = checked_state(pointer)
            best_path = pointer.parent / state['best_model']
        # Loading the validation winner restores its weights AND matching optimizer.
        model = tf.keras.models.load_model(best_path)
        shutil.copy2(best_path, folder / 'best.keras')
        shutil.copy2(source_scaler, folder / 'scalers.joblib')
        write_json(folder / 'history.json', state['history'])
        val = prediction(model, choose('val'), scalers)
        save_npz(folder / 'validation_predictions.npz', indices=indices['val'], w=val)
        mask = data[spec['n']][indices['val'], :, 3].astype(bool)
        error = (symlog(val) - symlog(data[spec['n']][indices['val'], :, 2])) ** 2
        stopping = replay_stopping(state['history'])
        result = dict(spec, run_id=run_id, epochs=state['epoch'], best_epoch=stopping['best_epoch'],
                      stopped_early=stopping['wait'] >= 30, resumed_from_epoch=150,
                      attempt=str(attempt.relative_to(output)),
                      fit_seconds=state['elapsed_seconds'],
                      continuation_fit_seconds=state['elapsed_seconds'] - read(Path(entry['pointer']))['elapsed_seconds'],
                      validation_mse=float(np.mean(np.sum(error * mask, axis=1) / mask.sum(axis=1))),
                      parameters=model.count_params(), model_bytes=(folder / 'best.keras').stat().st_size)
        # Reuse the existing native-reference evaluation without initializing a new fit campaign.
        evaluation = Campaign.__new__(Campaign)
        evaluation.jobs, evaluation.prepared = output / 'jobs', prepared
        evaluation.manifest, evaluation.data, evaluation.splits, evaluation.mu = manifest, data, splits, mu
        # An interrupted finalization may leave evaluations for another selected
        # checkpoint. Only complete.json permits reuse of a finished job.
        (folder / 'test_complete.json').unlink(missing_ok=True)
        Campaign.test(evaluation, result)
        with np.load(folder / 'test_predictions.npz') as predictions:
            frame = table2_metrics(data[spec['n']][predictions['indices']], predictions['w'])
        frame.to_csv(folder / 'test_table2_metrics.csv', index=False)
        import pandas as pd
        pd.DataFrame([trajectory_summary(frame)]).to_csv(folder / 'test_table2_summary.csv', index=False)
        files = ['best.keras', 'scalers.joblib', 'history.json', 'validation_predictions.npz',
                 'test_predictions.npz', 'test_metrics.csv', 'test_summary.csv',
                 'test_table2_metrics.csv', 'test_table2_summary.csv']
        result['hashes'] = {name: sha(folder / name) for name in files}
        write_json(done_path, result)
        print(f'[complete] {run_id}: stopped at {state["epoch"]}, selected epoch {stopping["best_epoch"]}', flush=True)


def run_workers(output, workers, threads):
    pending = deque(expected_jobs())
    active = []
    try:
        while pending or active:
            while pending and len(active) < workers:
                run_id = pending.popleft()
                process = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                                            '--output', str(output), '--worker', run_id,
                                            '--worker-threads', str(threads)], env=environment(threads))
                active.append((run_id, process))
            for run_id, process in list(active):
                code = process.poll()
                if code is not None:
                    active.remove((run_id, process))
                    if code:
                        raise RuntimeError(f'{run_id} failed (exit {code}); rerun the same command to recover')
            time.sleep(.5)
    finally:
        for _, process in active:
            if process.poll() is None:
                process.terminate()
        for _, process in active:
            process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--worker-threads', type=int, default=4)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--load-checkpoints', action='store_true', help='Also load and check all eleven optimizers')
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
        parser.error('Source and output must be separate directories, neither containing the other')
    config = verify_source(source, load=args.load_checkpoints)
    if args.verify_only:
        print(f'PASS: all 11 runs can continue from epoch 150. Output will be {output}; no training started.')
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
        write_json(output / 'COMPLETE.json', dict(neural_runs=len(runs), campaign_sha256=sha(path),
                   completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        print(f'All 11 neural runs and their native/FMS test metrics are complete: {output}', flush=True)


if __name__ == '__main__':
    main()
