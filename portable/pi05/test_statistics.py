"""Compare compact statistics with explicitly expanded episode action chunks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from data import chunk_weights, summary


class StatisticsTests(unittest.TestCase):
    def test_episode_boundaries_and_quantiles(self):
        rng = np.random.default_rng(31)
        for length in (1, 2, 7, 16, 19, 53):
            for horizon in (1, 4, 16):
                values = rng.normal(size=(length, 3))
                indices = [min(start + offset, length - 1)
                           for start in range(length) for offset in range(horizon)]
                expanded = values[indices]
                weights = chunk_weights(length, horizon)
                np.testing.assert_array_equal(weights, np.bincount(indices, minlength=length))
                result = summary(values, weights)
                for key, expected in (
                    ('mean', expanded.mean(axis=0)), ('std', expanded.std(axis=0)),
                    ('q01', np.quantile(expanded, .01, axis=0)),
                    ('q99', np.quantile(expanded, .99, axis=0)),
                ):
                    np.testing.assert_allclose(result[key], expected, atol=1e-12)

    def test_invalid_inputs(self):
        for length, horizon in ((0, 16), (1, 0), (-1, 16)):
            with self.assertRaises(ValueError):
                chunk_weights(length, horizon)
        with self.assertRaises(ValueError):
            summary(np.array([[np.nan]]))


if __name__ == '__main__':
    unittest.main()
