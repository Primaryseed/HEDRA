import unittest

import numpy as np

from hedra.depletion_cat import build


class TestCatalogue(unittest.TestCase):
    def check_hosts(self, x, mass, expected, **options):
        pos = np.zeros((len(x), 3))
        pos[:, 0] = x
        original = pos.copy()
        cat = build(pos, mass, np.ones(len(x)), 20, **options)
        keep = np.arange(len(x)) == expected
        np.testing.assert_array_equal(pos, original)
        np.testing.assert_array_equal(cat["host_of"], expected)
        np.testing.assert_array_equal(cat["host_mask"], keep)
        np.testing.assert_array_equal(cat["host_catalog"], np.flatnonzero(keep))
        np.testing.assert_array_equal(cat["removal_catalog"], np.flatnonzero(~keep))

    def test_chain(self):
        for chunk in (1, 2, None):
            self.check_hosts([6, 0, 3], [3, 1, 2], [0, 0, 0], chunk_size=chunk)

    def test_equal_mass_and_touching(self):
        self.check_hosts([0, 1, 5], [2, 2, 3], [0, 1, 2])

    def test_periodic(self):
        self.check_hosts([-1, 21], [1, 2], [1, 1])
        self.check_hosts([-1, 21], [1, 2], [0, 1], rid_factor=1)

    def test_strength_and_tie(self):
        self.check_hosts([0, 1, 4], [2, 1, 4], [0, 0, 2])
        self.check_hosts([0, 2, 4], [2, 1, 2], [0, 0, 2])

    def test_small_samples(self):
        self.check_hosts([], [], [])
        self.check_hosts([0], [1], [0])
        cat = build([[0, 0, 0]] * 2, [1, 2], [0, 0], 20)
        np.testing.assert_array_equal(cat["host_of"], [0, 1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            build([[0, 0, 0]], [1], [-1], 20)
