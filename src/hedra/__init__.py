"""
hedra — HEDRA halo-model toolkit.

Halo-model matter P_mm, halo-matter cross P_hm and halo auto P_hh power
spectra with constant collapse threshold delta_c = 1.686.

Modules
-------
constants        Physical constants
utils            Bin-midpoint helpers
cosmology        Background cosmology, P(k), sigma(M), D(z), f(z), neff
halo_physics     Spherical collapse, peak heights, mass definitions
halo_profile     Density profiles, c_model/alpha_model, Einasto FT lookup
halo_statistics  HMF/bias functionals, HRD, k-space exclusion, bridge helpers
perturbation     PT backends (linear xi, one-loop SPT, k-space interpolation)
halomodel_Pmm    Halo state (constant delta_c) + P_mm assembly (1h/2h/hu/uu/subhalo)
halomodel_Phm    Halo-matter cross P_hm (1h/2h/hu) for observed halo bins
halomodel_Phh    Halo auto P_hh with the b_hh (Warren-PBS) bias ingredient
subhalo          Subhalo 1-halo (SHMF) term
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
from . import halomodel_Pmm
from . import halomodel_Phm
from . import halomodel_Phh
from . import subhalo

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
    "halomodel_Pmm",
    "halomodel_Phm",
    "halomodel_Phh",
    "subhalo",
    "__version__",
]
