"""Run with PYTHONPATH=src python validation/test_unresolved.py."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from hedra import config, ingredients
from hedra.halomodel.phm import _select_ingredients


class UnresolvedTests(unittest.TestCase):
    def test_clip(self):
        a = {key: np.ones(1) for key in
             'nu M_ein nu_ein R_vir c alpha r_s rho_s nhalo bias dlnnu_ein'.split()}
        a.update(M=np.array([1e13]), M_bounds=np.array([[9e12, 1.1e13]]),
                 cos=SimpleNamespace(rho_cb=lambda z: 2.), z=0.)
        a['bias'][0] = 2.5
        with self.assertWarnsRegex(RuntimeWarning, 'raw b_unr=-0.5'):
            ing = ingredients.select(a, 0.)
        self.assertEqual((ing['F_halo'], ing['F_unr'], ing['f_unr']), (1.25, 0., .5))
        self.assertNotIn('b_unr', ing)
        self.assertIsNone(ingredients._unresolved_bias(0., 0.))

    def test_config_window(self):
        a = {key: np.ones(3) for key in 'nhalo bias R_vir r_s rho_s alpha'.split()}
        a.update(M=np.array([1e12, 1e13, 1e14]), z=0.)
        with patch.multiple(config, LOG_M_LO=12.5, LOG_M_HI=13.5):
            np.testing.assert_array_equal(_select_ingredients(a)['M'], [1e13])


if __name__ == '__main__':
    unittest.main()
