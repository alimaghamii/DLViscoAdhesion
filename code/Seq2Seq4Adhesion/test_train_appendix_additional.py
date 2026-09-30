"""Synthetic tests for the four fresh fits; no production training is started."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import train_appendix_additional as runner
os.environ.update(runner.environment(1))

import numpy as np
import tensorflow as tf
from revision_data import write_json, save_npz, resample, sha
from revision_models import masked_mse


class ConstantValidation(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs['val_loss'] = 1.


class InterruptAfterFive(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if epoch == 4:
            raise RuntimeError('simulated interruption')


def tiny_model(name, n):
    seq, mu = tf.keras.Input((n, 4)), tf.keras.Input((1,))
    joined = tf.keras.layers.Concatenate()([seq, tf.keras.layers.RepeatVector(n)(mu)])
    out = tf.keras.layers.Dense(1)(joined)
    model = tf.keras.Model([seq, mu], out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=masked_mse)
    return model


class AdditionalTests(unittest.TestCase):
    def test_exact_four_requested_fits(self):
        jobs = runner.expected_jobs()
        self.assertEqual(set(jobs), {
            'M1-concat_N120_random_full_s1343', 'M4-concat_N120_random_full_s1343',
            'M1-concat_N120_B3_full_s1337', 'M1-concat_N120_B4_full_s1337'})
        self.assertEqual(runner.POLICY['initial_epoch'], 0)
        self.assertEqual(runner.POLICY['epochs'], 600)
        self.assertEqual(runner.POLICY['early_stopping_patience'], 30)

    def test_fresh_fit_then_resume_preserves_stopping_and_optimizer(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'job'
            folder.mkdir()
            spec = next(iter(runner.expected_jobs().values()))
            inputs = [np.ones((3, 120, 4), dtype='float32'), np.ones((3, 1), dtype='float32')]
            target = np.stack([np.zeros((3, 120)), np.ones((3, 120))], axis=-1).astype('float32')
            indices = dict(train=np.array([0]), val=np.array([1]), test=np.array([2]))
            real_callbacks = runner.make_callbacks

            def interrupted(*args):
                return [ConstantValidation(), *real_callbacks(*args), InterruptAfterFive()]

            with patch('revision_models.build', side_effect=tiny_model) as build:
                with patch.object(runner, 'make_callbacks', side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                        runner.fit_job(folder, spec, inputs, target, indices)
                build.assert_called_once_with('M1-concat', 120)
            pointer, state = runner.latest_recovery(folder)
            self.assertEqual(state['epoch'], 5)
            self.assertEqual(runner.read(pointer.parent / 'initialization.json')['restored_epoch'], 0)

            def plateau(*args):
                return [ConstantValidation(), *real_callbacks(*args)]

            with patch('revision_models.build', side_effect=AssertionError('Resume rebuilt model')):
                with patch.object(runner, 'make_callbacks', side_effect=plateau):
                    best, state, attempt = runner.fit_job(folder, spec, inputs, target, indices)
            self.assertEqual(runner.read(attempt / 'initialization.json')['restored_epoch'], 5)
            self.assertEqual((state['epoch'], state['callbacks']['best_epoch'], state['callbacks']['wait']), (31, 1, 30))
            last = tf.keras.models.load_model(attempt / state['model'])
            self.assertEqual(int(last.optimizer.iterations.numpy()), 31)
            self.assertAlmostEqual(float(last.optimizer.learning_rate.numpy()), 5e-5)
            self.assertEqual(int(tf.keras.models.load_model(best).optimizer.iterations.numpy()), 1)
            with patch.object(tf.keras.Model, 'fit', side_effect=AssertionError('Stopped job retrained')):
                _, finished, _ = runner.fit_job(folder, spec, inputs, target, indices)
                self.assertEqual(finished['epoch'], 31)

    def test_worker_saves_metrics_and_skips_finished_job(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / 'source', Path(temp) / 'output'
            prepared = source / 'data'
            (prepared / 'native').mkdir(parents=True)
            sample = dict(t=np.arange(28, dtype=float),
                          x=np.r_[np.linspace(-1, 5, 10), np.full(8, 5.), np.linspace(4.5, -2, 10)],
                          w=np.sin(np.arange(28) / 4), intervals=np.array([10, 9, 11]))
            data = {n: np.stack([resample(sample, n)] * 3) for n in (90, 120, 150)}
            records = []
            for i, mu in enumerate((.2, .3, .4)):
                save_npz(prepared / 'native' / f'{i}.npz', **sample)
                records.append(dict(cache=f'{i}.npz', source_id=str(i), mu=mu,
                                    t_load_end=9., t_dwell_end=17., t_end=27., complete_force=True,
                                    band='B1', v_load=1., v_unload=1., dwell=8., peak=5., bem_seconds=1.))
            write_json(prepared / 'dataset.json', dict(records=records))
            save_npz(prepared / 'fms.npz', **{f'fms{n}': values for n, values in data.items()})
            save_npz(prepared / 'splits.npz', **{
                f'{split}_{key}': np.array([i]) for split in ('random', 'B1', 'B2', 'B3', 'B4')
                for i, key in enumerate(('train', 'val', 'test'))})
            write_json(output / 'campaign.json', dict(source=str(source), jobs=runner.expected_jobs(),
                       policy=runner.POLICY, code={}))
            before = {p: sha(p) for p in source.rglob('*') if p.is_file()}
            run_id = next(iter(runner.expected_jobs()))
            real_callbacks = runner.make_callbacks

            def plateau(*args):
                return [ConstantValidation(), *real_callbacks(*args)]

            with patch('revision_models.build', side_effect=tiny_model):
                with patch.object(runner, 'make_callbacks', side_effect=plateau):
                    runner.worker(output, run_id)
            folder = output / 'jobs' / run_id
            done = runner.read(folder / 'complete.json')
            self.assertEqual((done['epochs'], done['best_epoch'], done['initialization']), (31, 1, 'fresh'))
            self.assertTrue(done['stopped_early'])
            self.assertTrue((folder / 'test_table2_metrics.csv').is_file())
            self.assertTrue((folder / 'test_metrics.csv').is_file())
            self.assertEqual(before, {p: sha(p) for p in source.rglob('*') if p.is_file()})
            with patch.object(tf.keras.Model, 'fit', side_effect=AssertionError('Completed job retrained')):
                runner.worker(output, run_id)

    def test_four_worker_dispatch(self):
        launched = []

        class Process:
            def __init__(self, command, **kwargs):
                launched.append(command)
            def poll(self):
                # All four fits must launch before the scheduler waits for one.
                if len(launched) != 4:
                    raise AssertionError('Scheduler did not launch four workers')
                return 0
            def wait(self):
                return 0

        with tempfile.TemporaryDirectory() as temp:
            with patch.object(runner.subprocess, 'Popen', Process), patch.object(runner.time, 'sleep'):
                runner.run_workers(Path(temp), 4, 4)
        self.assertEqual({cmd[cmd.index('--worker') + 1] for cmd in launched}, set(runner.expected_jobs()))


if __name__ == '__main__':
    unittest.main()
