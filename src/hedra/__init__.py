"""
hedra — HEDRA halo-model toolkit.

Halo-model matter P_mm, halo-matter cross P_hm and halo auto P_hh power
spectra.

Modules
-------
constants        Physical constants
utils            Bin-midpoint helpers
cosmology        Background cosmology, P(k), sigma(M), D(z), f(z), neff
halo_physics     Spherical collapse, peak heights, mass definitions
halo_profile     Density profiles, c_model/alpha_model, Einasto FT lookup
halo_statistics  HMF/bias functionals, HRD, k-space exclusion, bridge helpers
perturbation     PT backends (linear xi, one-loop SPT, k-space interpolation)
ingredients      Shared halo model ingredients
depletion_cat    Periodic depletion-radius catalogue selection
halomodel        Matter, halo-matter and halo auto spectra
config           Model constants and default grids
"""

from . import constants
from . import utils
from . import cosmology
from . import halo_physics
from . import halo_profile
from . import halo_statistics
from . import perturbation
from . import config
from . import ingredients
from . import depletion_cat
from . import halomodel

__version__ = "0.1.0"

__all__ = [
    "constants",
    "utils",
    "cosmology",
    "halo_physics",
    "halo_profile",
    "halo_statistics",
    "perturbation",
    "config",
    "ingredients",
    "depletion_cat",
    "halomodel",
    "__version__",
]
