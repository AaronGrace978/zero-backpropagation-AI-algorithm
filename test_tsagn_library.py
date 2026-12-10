import math
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmark_chaos import mackey_glass, run_seed
from tsagn import TSAGN


def stream(sites, steps):
    rng = Random(43)
    for tick in range(steps):
        x = [rng.uniform(-1, 1) for _ in range(sites)]
        carrier = [(math.cos(0.11 * tick), math.sin(0.11 * tick)), *([(0.0, 0.0)] * (sites - 1))]
        yield x, carrier


class LibraryTests(unittest.TestCase):
    def test_step_is_causal_and_validates_before_updating(self):
        model = TSAGN(4, 2)
        first = model.step([0, 0, 0, 0])
        self.assertEqual(first.forecast, (0.0,) * 4)
        self.assertEqual(first.friction, (0.0,) * 4)
        for x in ([0, 0], [0, 0, 0, math.nan], [0, 0, 0, 1.01]):
            with self.assertRaises(ValueError):
                model.step(x)
        with self.assertRaises(ValueError):
            model.step([0] * 4, carrier=[(0, 1)])
        second = model.step([0.5, -0.5, 0, 1])
        self.assertEqual(second.stats.tick, 2)
        self.assertEqual(second.friction, (0.25, 0.25, 0.0, 1.0))
        np.testing.assert_allclose(second.surprise, np.array(second.friction) * (0.36 - 0.045))

    def test_portable_matches_v3_across_splits_and_carrier_lock(self):
        models = [TSAGN(16, 8, 9, backend=name, threshold_scale=0.2)
                  for name in ("python", "numpy")]
        splits = 0
        for x, carrier in stream(16, 190):
            left, right = [model.step(x, carrier=carrier) for model in models]
            for field in ("forecast", "friction", "surprise"):
                np.testing.assert_allclose(getattr(left, field), getattr(right, field), atol=2e-12, rtol=0)
            self.assertEqual(left.stats, right.stats)
            splits += left.stats.mitosis
            self.assertTrue(all(abs(value) <= 1 for value in left.forecast))
            self.assertLessEqual(left.stats.active_edges, 2 * left.stats.live_nodes)
        self.assertGreater(splits, 0)
        self.assertAlmostEqual(models[0]._engine.omega[0], 0.11)

    def test_checkpoint_preserves_trial_phase_and_pending_forecast(self):
        series = list(stream(12, 180))
        with TemporaryDirectory() as directory:
            for backend in ("python", "numpy"):
                model = TSAGN(12, 6, backend=backend, threshold_scale=0.2)
                for tick, (x, carrier) in enumerate(series):
                    model.step(x, carrier=carrier)
                    if any(model._engine.trial_left) and model._engine.locked[0]:
                        break
                self.assertGreaterEqual(tick, 85)
                self.assertLess(tick, len(series) - 10)
                before = Path(directory) / "before.npz"
                after = Path(directory) / "after.npz"
                model.save(before)
                restored = TSAGN.load(before)
                restored.save(after)
                self.assertEqual(before.read_bytes(), after.read_bytes())
                with np.load(before, allow_pickle=False) as archive:
                    self.assertEqual(archive["state"].dtype, np.uint8)
                for x, carrier in series[tick + 1:]:
                    self.assertEqual(model.step(x, carrier=carrier), restored.step(x, carrier=carrier))
                converted = TSAGN.load(before, backend="numpy" if backend == "python" else "python")
                again = TSAGN.load(before)
                for x, carrier in series[tick + 1:tick + 4]:
                    # Restoring a different backend retains the state, with numeric roundoff.
                    left, right = again.step(x, carrier=carrier), converted.step(x, carrier=carrier)
                    np.testing.assert_allclose(left.forecast, right.forecast, atol=2e-12, rtol=0)

    def test_invalid_checkpoint_and_fresh_checkpoint(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            path.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(ValueError, "invalid TSAGN checkpoint"):
                TSAGN.load(path)
            model = TSAGN(3, 1)
            model.save(path)
            restored = TSAGN.load(path)
            self.assertEqual(model.step([0.1, 0.2, 0.3]), restored.step([0.1, 0.2, 0.3]))


class MackeyGlassTests(unittest.TestCase):
    def test_delay_changes_only_after_the_scheduled_transition(self):
        early = mackey_glass(8, 3, 20, 8, warmup=40, substeps=5)
        late = mackey_glass(8, 3, 20, 15, warmup=40, substeps=5)
        self.assertEqual(early.shape, (21, 9))
        self.assertTrue(np.all(np.abs(early) <= 1))
        np.testing.assert_array_equal(early[:9], late[:9])
        self.assertTrue(np.any(early[9] != late[9]))

    def test_benchmark_frozen_shares_predictions_through_first_switch_tick(self):
        rows = list(run_seed(8, channels=3, probes=4, steps=20, flip=10))
        self.assertEqual([row["tau"] for row in rows], [17] * 10 + [30] * 10)
        self.assertTrue(all(row["frozen"] == row["tsagn"] for row in rows[:11]))
        self.assertTrue(all(0 <= row["tsagn"] <= 4 for row in rows))


if __name__ == "__main__":
    unittest.main()
