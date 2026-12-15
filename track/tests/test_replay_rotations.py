"""Synthetic checks for the delayed-rotation replay. Run with Python and NumPy."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_rotations import evaluate, paired, replay


I = np.eye(3)
X = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
Y = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])


class ReplayTests(unittest.TestCase):
    def test_noncommuting_increment_and_replacement(self):
        fast = np.array([[I, X, Y @ X, X, I]])
        slow = np.array([[I, Y, I, I, X]])
        rows = replay(fast, slow, period=2)
        np.testing.assert_array_equal(rows["hold"][0], [I, X, Y, Y, I])
        np.testing.assert_array_equal(rows["advance"][0], [I, X, Y @ Y, Y, X.T])
        np.testing.assert_array_equal(rows["compact"], fast)

    def test_late_and_immediate_updates(self):
        fast = np.tile(I, (1, 5, 1, 1))
        slow = np.tile(Y, (1, 5, 1, 1))
        for delay, expected in [(0, 4), (1, 3), (2, 2), (8, 0)]:
            row = evaluate(fast, slow, slow, ["r"], period=2, delay=delay)
            self.assertEqual(row["hits"], {"compact": 0, "hold": expected, "advance": expected})
            self.assertNotIn("recording_bootstrap_95_pp", row["advance_vs_hold"])

    def test_recordings_are_the_sampling_unit(self):
        wins = np.array([[True], [True], [False], [True]])
        row = paired(wins, ~wins, ["a", "a", "b", "b"])
        self.assertEqual(row["recordings"], 2)
        self.assertEqual(row["improved"], 1)
        self.assertEqual(row["delta_pp"], 50)
        np.testing.assert_allclose(row["recording_bootstrap_95_pp"], [0, 100])

    def test_rejects_reflections_and_bad_inputs(self):
        r = I[None, None]
        for bad in [-r, r * np.nan, r[:, :0], r[0], np.tile(r, (2, 1, 1, 1))]:
            with self.assertRaises(ValueError):
                replay(r, bad)
        for period, delay in [(0, 1), (1, -1)]:
            with self.assertRaises(ValueError):
                replay(r, r, period, delay)


if __name__ == "__main__":
    unittest.main()
