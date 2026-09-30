"""Continuation tests use tiny synthetic models, never the production fits."""
import os
from pathlib import Path
import tempfile
import unittest

from continue_appendix_training import (
    environment, expected_jobs, replay_stopping, make_callbacks, checked_state, latest_recovery,
    worker,
)
os.environ.update(environment(1))

import numpy as np
import tensorflow as tf


def history150():
    return [dict(epoch=i, loss=1., val_loss=1. / min(i, 140),
                 learning_rate=1e-4, elapsed_seconds=float(i)) for i in range(1, 151)]


def initial_state():
    return dict(epoch=150, history=history150(), elapsed_seconds=150.,
                callbacks=dict(lr_best=1. / 140, lr_wait=10, cooldown_counter=0))


def tiny_model():
    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([tf.keras.Input((1,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss='mse')
    model.train_on_batch(np.ones((2, 1)), np.zeros((2, 1)))
    return model


def drive(model, callbacks, start, end):
    model.stop_training = False
    for callback in callbacks:
        callback.set_model(model)
        callback.on_train_begin()
    for epoch in range(start, end):
        model.train_on_batch(np.ones((2, 1)), np.zeros((2, 1)))
        logs = dict(loss=1., val_loss=.1)
        for callback in callbacks:
            callback.on_epoch_end(epoch, logs)
        if model.stop_training:
            break
    return epoch + 1


class ContinuationTests(unittest.TestCase):
    def test_schedule_and_historical_patience(self):
        self.assertEqual(len(expected_jobs()), 11)
        self.assertFalse(any('XGBoost' in job for job in expected_jobs()))
        state = replay_stopping(history150())
        self.assertEqual((state['best_epoch'], state['wait'], state['first_stop']), (140, 10, None))
        with self.assertRaises(ValueError):
            replay_stopping(history150()[1:])

    def test_interruption_preserves_optimizer_scheduler_and_stop_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full = root / 'full' / 'attempt-1'
            partial = root / 'split' / 'attempt-1'
            resumed = root / 'split' / 'attempt-2'
            for attempt in (full, partial, resumed):
                (attempt / 'recovery').mkdir(parents=True)
            model = tiny_model()
            model.save(full / 'recovery/initial_best.keras')
            # Compare the stopping epoch against the installed Keras implementation.
            reference = tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=30)
            reference.set_model(model)
            reference.on_train_begin()
            for row in history150():
                reference.on_epoch_end(row['epoch'] - 1, {'val_loss': row['val_loss']})
            for epoch in range(150, 600):
                reference.on_epoch_end(epoch, {'val_loss': .1})
                if model.stop_training:
                    break
            self.assertEqual(epoch + 1, 170)
            full_callbacks = make_callbacks(tf, full, initial_state(), full / 'recovery/initial_best.keras')
            self.assertEqual(drive(model, full_callbacks, 150, 600), 170)
            final_weights = model.get_weights()
            final_optimizer = [v.numpy() for v in model.optimizer.variables]
            full_state = checked_state(full / 'recovery.json')
            self.assertTrue(full_state['stopped_early'])
            self.assertEqual(full_state['callbacks']['wait'], 30)
            self.assertEqual(full_state['callbacks']['best_epoch'], 140)
            self.assertAlmostEqual(float(model.optimizer.learning_rate.numpy()), 5e-5)
            model = tiny_model()
            model.save(partial / 'recovery/initial_best.keras')
            callbacks = make_callbacks(tf, partial, initial_state(), partial / 'recovery/initial_best.keras')
            self.assertEqual(drive(model, callbacks, 150, 161), 161)
            pointer, state = latest_recovery(root / 'split')
            self.assertEqual(state['epoch'], 161)
            model = tf.keras.models.load_model(pointer.parent / state['model'])
            import shutil
            best = resumed / 'recovery/initial_best.keras'
            shutil.copy2(pointer.parent / state['best_model'], best)
            callbacks = make_callbacks(tf, resumed, state, best)
            self.assertEqual(drive(model, callbacks, 161, 600), 170)
            for actual, expected in zip(model.get_weights(), final_weights):
                np.testing.assert_array_equal(actual, expected)
            for actual, expected in zip(model.optimizer.variables, final_optimizer):
                np.testing.assert_array_equal(actual.numpy(), expected)
            split_state = checked_state(resumed / 'recovery.json')
            self.assertEqual(split_state['callbacks'], full_state['callbacks'])
            self.assertEqual([r['epoch'] for r in split_state['history']], list(range(1, 171)))
            # A torn newest checkpoint falls back to the verified prior generation.
            (resumed / split_state['model']).write_bytes(b'interrupted write')
            _, recovered = latest_recovery(root / 'split')
            self.assertEqual(recovered['epoch'], 169)

    def test_real_fit_respects_total_epoch_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp) / 'attempt-1'
            (attempt / 'recovery').mkdir(parents=True)
            model = tiny_model()
            best = attempt / 'recovery/initial_best.keras'
            model.save(best)
            # A short fit exercises the same initial_epoch semantics as production.
            callbacks = make_callbacks(tf, attempt, initial_state(), best)
            x, y = np.ones((2, 1)), np.zeros((2, 1))
            model.fit(x, y, validation_data=(x, y), initial_epoch=150,
                      epochs=152, batch_size=2, callbacks=callbacks, verbose=0)
            state = checked_state(attempt / 'recovery.json')
            self.assertEqual(state['epoch'], 152)
            self.assertEqual(len(state['history']), 152)
            self.assertEqual(int(model.optimizer.iterations.numpy()), 3)

    def test_worker_finishes_evaluates_and_skips_completed_job(self):
        from unittest.mock import patch
        import joblib
        from revision_data import resample, save_npz, write_json, sha
        from revision_models import fit_scalers, masked_mse, prepare_inputs
        from continue_appendix_training import read
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / 'source', Path(temp) / 'output'
            run_id, spec = next(iter(expected_jobs().items()))
            source_job = source / 'jobs' / run_id
            attempt = source_job / 'attempt-1'
            (attempt / 'recovery').mkdir(parents=True)
            prepared = source / 'data'
            (prepared / 'native').mkdir(parents=True)
            sample = dict(t=np.arange(28, dtype=float),
                          x=np.r_[np.linspace(-1, 5, 10), np.full(8, 5.), np.linspace(4.5, -2, 10)],
                          w=np.sin(np.arange(28) / 4), intervals=np.array([10, 9, 11]))
            data = {n: np.stack([resample(sample, n)] * 3) for n in (90, 120, 150)}
            mu = np.array([.2, .3, .4])
            records = []
            for i in range(3):
                save_npz(prepared / 'native' / f'{i}.npz', **sample)
                records.append(dict(cache=f'{i}.npz', source_id=str(i), mu=float(mu[i]),
                                    t_load_end=9., t_dwell_end=17., t_end=27., complete_force=True,
                                    band='B1', v_load=1., v_unload=1., dwell=8., peak=5., bem_seconds=1.))
            write_json(prepared / 'dataset.json', dict(records=records))
            save_npz(prepared / 'fms.npz', **{f'fms{n}': value for n, value in data.items()})
            save_npz(prepared / 'splits.npz', **{
                f'{split}_{key}': np.array([i]) for split in ('random', 'B1', 'B2', 'B3', 'B4')
                for i, key in enumerate(('train', 'val', 'test'))})
            scalers = fit_scalers(data[120], mu, np.array([0]))
            joblib.dump(scalers, source_job / 'scalers.joblib')
            seq, tab = tf.keras.Input((120, 4)), tf.keras.Input((1,))
            joined = tf.keras.layers.Concatenate()([seq, tf.keras.layers.RepeatVector(120)(tab)])
            pred = tf.keras.layers.Dense(1, kernel_initializer='zeros', bias_initializer=tf.keras.initializers.Constant(10.))(joined)
            model = tf.keras.Model([seq, tab], pred)
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=masked_mse)
            inputs, target = prepare_inputs(data[120], mu, scalers)
            model.train_on_batch([x[:1] for x in inputs], target[:1])
            checkpoint = attempt / 'recovery/epoch-00150.keras'
            model.save(checkpoint)
            rows = [dict(epoch=i, loss=1., val_loss=.1 / min(i, 121),
                         learning_rate=1e-4, elapsed_seconds=float(i)) for i in range(1, 151)]
            state = dict(epoch=150, history=rows, elapsed_seconds=150.,
                         model=str(checkpoint.relative_to(attempt)), model_sha256=sha(checkpoint),
                         best_model=str(checkpoint.relative_to(attempt)), best_model_sha256=sha(checkpoint),
                         callbacks=dict(lr_best=.1 / 121, lr_wait=9, cooldown_counter=0))
            pointer = attempt / 'recovery.json'
            write_json(pointer, state)
            entry = dict(spec=spec, pointer=str(pointer), pointer_sha256=sha(pointer),
                         scaler_sha256=sha(source_job / 'scalers.joblib'))
            write_json(output / 'campaign.json', dict(source=str(source), jobs={run_id: entry}))
            before = {p: sha(p) for p in source.rglob('*') if p.is_file()}
            worker(output, run_id)
            folder = output / 'jobs' / run_id
            done = read(folder / 'complete.json')
            self.assertEqual((done['epochs'], done['best_epoch'], done['stopped_early']), (151, 121, True))
            self.assertTrue((folder / 'test_table2_summary.csv').exists())
            self.assertTrue((folder / 'test_metrics.csv').exists())
            self.assertEqual(before, {p: sha(p) for p in source.rglob('*') if p.is_file()})
            with patch.object(tf.keras.Model, 'fit', side_effect=AssertionError('Completed job retrained')):
                worker(output, run_id)


if __name__ == '__main__':
    unittest.main()
