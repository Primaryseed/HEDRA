"""hedra.config — Model constants and default grids.

All numerical constants of the model and the default grids live here.
"""

import numpy as np

from .utils import BinToMid
from .constants import DELTA_COLLAPSE

# ── Background snapshot grid ──
Z_LIST = np.array([3.00, 2.50, 2.00, 1.75, 1.50, 1.25,
                   1.00, 0.80, 0.50, 0.25, 0.10, 0.00])
# default snapshot subset: Z_LIST[ISNAP_ARR] = [0, 0.5, 1, 2, 3]
ISNAP_ARR = [11, 8, 6, 2, 0]

# ── Halo ingredients grid ──
MDEF = 'vir'
M_BINS = np.logspace(10.0, 16.0, 61)   # 60 bins, 0.1 dex
M_MID = BinToMid(M_BINS, log=True)
N_BINS = len(M_MID)

# ── Pmm mass window ──
LOG_M_LO = 11.5
LOG_M_HI = 16.0

# ── halo ingredients ──
DC = float(DELTA_COLLAPSE)
HMF_WARREN = {'A': 0.692702, 'a': 0.710833, 'p': -0.761319, 'b': 0.444053}
BIAS_PBS = {'a': 0.716729, 'p': -0.950201, 'b': 0.217506}

# ── R_id / R_vir factor parameters ──
RID_PARAMS = {'A0': 1.4096, 'A1': -0.6504, 'B0': 2.7753, 'C0': 0.7796}

# ── power spectrum grid ──
K_RANGE = (-2.0, 1.0, 80)
K_HM = np.logspace(K_RANGE[0], K_RANGE[1], K_RANGE[2])

# ── SHMF subhalo parameters (paper Sec. 4.2) ──
# nbar_sub(m|M) = (A_sub / m) (M / M0) (m / M0)^(-alpha_sub)
# A_sub(z) = [e0 + e1 w(z)] * sigma8_cb(z)^(f0 + f1 w(z)),
# w(z) = w0 + wa z/(1+z).  P_sub_1h is computed at unit A_sub;
# a_sub(cos, z) gives the amplitude.
ALPHA_SUB = 0.95
M0_SUB = 1e10              # h^-1 M_sun
M_SUB_MIN = 1e10          # h^-1 M_sun
SUB_M_BINS_PER_DEX = 5
A_SUB_PL = {'e0': -0.0060, 'e1': -0.0622, 'f0': -1.3943, 'f1': -0.4533}


# Calibrated unit halo clustering. Distances in Mpc/h.
UNIT_HALO_PARAMS = {"gamma": 1.58, "r_t": 8.0, "delta_r": 2.0}
