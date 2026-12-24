"""Check subhalo warnings without running CAMB."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from hedra.halomodel import subhalo as sub


class SubhaloWarnings(unittest.TestCase):
    def setUp(self):
        self.ing = dict(z=0., M=np.array([1e13]), c=np.array([5.]),
                        alpha=np.array([.2]), nhalo=np.ones(1))
        self.cos = SimpleNamespace(w0=0., wa=0., rho_cb=lambda z: 1.)
        self.k = np.array([.1, 1.])

    @patch.object(sub, "sigma8_cb", return_value=1.)
    def test_negative_amplitude(self, sigma):
        with self.assertWarnsRegex(RuntimeWarning, "Invalid A_sub"):
            self.assertLess(sub.a_sub(self.cos, 0.), 0.)

    @patch.object(sub.hp, "M_to_R", return_value=1.)
    @patch.object(sub.prof.EinastoProfile, "from_mass")
    def test_conversion_and_profile(self, make, radius):
        with patch.object(sub, "brentq", side_effect=ValueError):
            with self.assertWarnsRegex(RuntimeWarning, "Skipping 1 of 1 host"):
                result = sub.compute_subhalo_1h(self.cos, self.ing, self.k)
            np.testing.assert_array_equal(result, np.zeros(2))
        make.return_value.mass_profile.return_value = 1e12
        make.return_value._fourier_truncated_grid.return_value = [np.nan, 1.]
        with (patch.object(sub, "brentq", return_value=1.),
              patch.object(sub, "c_model", side_effect=lambda c,z,m: np.ones_like(m)),
              patch.object(sub.hp, "nu_m", return_value=1.),
              patch.object(sub, "alpha_model", side_effect=lambda c,z,n,m: np.ones_like(m)),
              self.assertWarnsRegex(RuntimeWarning, "Nonfinite subhalo")):
            result = sub.compute_subhalo_1h(self.cos, self.ing, self.k)
        self.assertEqual(result[0], 0.)
        self.assertGreater(result[1], 0.)


if __name__ == "__main__":
    unittest.main()
