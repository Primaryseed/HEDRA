"""
hedra.halo_physics
---------------------
Spherical collapse thresholds, peak heights, mass definitions, and
mass <-> radius conversions.

No fitting formulae live here -- those belong in halo_profile (concentration)
or halo_statistics (HMF).

Usage
-----
    from hedra import cosmology as mycos
    from hedra import halo_physics as hp

    cos = mycos.set_cosmos(...)

    dc  = hp.delta_c(cos, z=0.5)
    nu  = hp.nu_m(cos, z=0, M=1e14)
    M   = hp.m_nu(cos, z=0, nu=nu)
    R   = hp.M_to_R(cos, z=0, mdef='200c', M=1e14)
    R_L = hp.lagrangian_R(cos, M=1e14)
"""

import numpy as np
from scipy.optimize import brentq

import hedra.constants as const
from hedra.cosmology import Cosmology


# ════════════════════════════════════════════════════════════════════════════
# Spherical collapse thresholds
# ════════════════════════════════════════════════════════════════════════════

def delta_c(cos: Cosmology, z):
    """
    Linear collapse threshold delta_c(z) from the fitting formula of
    Nakamura & Suto (1997):

        delta_c = (3/20) * (12 pi)^(2/3) * [1 + 0.0123 * log10(Om(z))]

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like

    Returns
    -------
    delta_c : scalar or ndarray
    """
    Omz = cos.Om(z)
    return (3.0 / 20.0) * (12.0 * np.pi) ** (2.0 / 3.0) * (1.0 + 0.0123 * np.log10(Omz))


# ════════════════════════════════════════════════════════════════════════════
# Lagrangian radius
# ════════════════════════════════════════════════════════════════════════════

def lagrangian_R(cos: Cosmology, M):
    """
    Lagrangian radius corresponding to a mass M:

        R = (3 M / 4 pi rho_m0)^(1/3)

    rho_m0 is the comoving mean matter density, so R is independent of z.

    Parameters
    ----------
    cos : Cosmology
    M : scalar or array-like  [M_sun / h]

    Returns
    -------
    R : scalar or ndarray  [Mpc / h]
    """
    scalar = np.ndim(M) == 0
    M = np.atleast_1d(np.asarray(M, dtype=float))
    R = (3.0 * M / (4.0 * np.pi * cos.rho_cb0)) ** (1.0 / 3.0)
    return float(R[0]) if scalar else R


# ════════════════════════════════════════════════════════════════════════════
# Mass definition parser
# ════════════════════════════════════════════════════════════════════════════

def parse_mdef(mdef: str) -> tuple:
    """
    Parse a mass definition string into a (type, delta) pair.

    Supported formats:
        '<delta>c'  : overdensity w.r.t. critical density   e.g. '200c'
        '<delta>m'  : overdensity w.r.t. mean matter density e.g. '200m'
        'vir'       : virial overdensity (Bryan & Norman 1998)

    Returns
    -------
    mdef_type : str   ('c', 'm', or 'vir')
    mdef_delta : int or None
    """
    if mdef == 'vir':
        return 'vir', None
    elif mdef.endswith('c'):
        return 'c', int(mdef[:-1])
    elif mdef.endswith('m'):
        return 'm', int(mdef[:-1])
    else:
        raise ValueError(
            f"Invalid mass definition '{mdef}'. "
            "Expected '<delta>c', '<delta>m', or 'vir'."
        )


# ════════════════════════════════════════════════════════════════════════════
# Virial overdensity
# ════════════════════════════════════════════════════════════════════════════

def delta_vir(cos: Cosmology, z, component: str = 'cb'):
    """
    Virial overdensity Delta_vir(z) relative to the critical density,
    from Bryan & Norman (1998):

        x = Omega(z) - 1
        Delta_vir = 18 pi^2 + 82 x - 39 x^2

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like
    component : 'cb' (default) or 'total'
        'cb'    -> Omega_cb(z)  (CDM + baryons, no neutrinos)
        'total' -> Omega_m(z)   (CDM + baryons + neutrinos)

    Returns
    -------
    Delta_vir : scalar or ndarray
    """
    if component == 'cb':
        x = cos.Ocb(z) - 1.0
    else:
        x = cos.Om(z) - 1.0
    return 18.0 * np.pi**2 + 82.0 * x - 39.0 * x**2


# ════════════════════════════════════════════════════════════════════════════
# Density threshold
# ════════════════════════════════════════════════════════════════════════════

def density_threshold(cos: Cosmology, z, mdef: str):
    """
    Overdensity density threshold rho_Delta(z) for a given mass definition.

        '<delta>c'  ->  delta * rho_c(z)
        '<delta>m'  ->  delta * rho_m(z)
        'vir'       ->  Delta_vir(z) * rho_c(z)

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like
    mdef : str

    Returns
    -------
    rho_threshold : scalar or ndarray  [M_sun h^2 / Mpc^3]
    """
    mdef_type, mdef_delta = parse_mdef(mdef)

    if mdef_type == 'c':
        return mdef_delta * cos.rho_c(z)
    elif mdef_type == 'm':
        return mdef_delta * cos.rho_m(z)
    elif mdef_type == 'vir':
        return delta_vir(cos, z) * cos.rho_c(z)


# ════════════════════════════════════════════════════════════════════════════
# Mass <-> radius conversions
# ════════════════════════════════════════════════════════════════════════════

def M_to_R(cos: Cosmology, z, mdef: str, M):
    """
    Convert spherical overdensity mass to the corresponding radius.

        R = ( 3 M / 4 pi rho_Delta(z) )^(1/3)

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like
    mdef : str
    M : scalar or array-like  [M_sun / h]

    Returns
    -------
    R : scalar or ndarray  [Mpc / h]
    """
    rho = density_threshold(cos, z, mdef)
    return (3.0 * M / (4.0 * np.pi * rho)) ** (1.0 / 3.0)


def R_to_M(cos: Cosmology, z, mdef: str, R):
    """
    Convert spherical overdensity radius to the corresponding mass.

        M = (4/3) pi rho_Delta(z) R^3

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like
    mdef : str
    R : scalar or array-like  [Mpc / h]

    Returns
    -------
    M : scalar or ndarray  [M_sun / h]
    """
    rho = density_threshold(cos, z, mdef)
    return (4.0 / 3.0) * np.pi * rho * R**3


# ════════════════════════════════════════════════════════════════════════════
# Peak height: nu_m, m_nu
# ════════════════════════════════════════════════════════════════════════════

def nu_m(cos: Cosmology, z: float, M, use_fitting_formula: bool = False):
    """
    Peak height nu = delta_c / sigma(M, z).

    Parameters
    ----------
    cos : Cosmology
    z : float
    M : scalar or array-like  [M_sun / h]
    use_fitting_formula : bool, optional (default False)
        False -> delta_c = const.DELTA_COLLAPSE (~1.686, EdS value)
        True  -> delta_c = delta_c(cos, z) (Nakamura & Suto 1997)

    Returns
    -------
    nu : scalar or ndarray
    """
    scalar_M = np.ndim(M) == 0
    M = np.atleast_1d(np.asarray(M, dtype=float))

    sigmaR = np.atleast_1d(np.asarray(cos.sigmaM(z, M), dtype=float))

    dc = delta_c(cos, z) if use_fitting_formula else const.DELTA_COLLAPSE
    nu = dc / sigmaR

    if scalar_M:
        return float(nu[0])
    return nu


def m_nu(
    cos: Cosmology,
    z: float,
    nu: float,
    use_fitting_formula: bool = False,
    log10M_min: float = 4.0,
    log10M_max: float = 18.0,
    tol: float = 1e-6,
):
    """
    Inverse of nu_m: given a peak height nu, find the halo mass M.

    Uses Brent's method in log10(M) space.

    Parameters
    ----------
    cos : Cosmology
    z : float
    nu : float
    use_fitting_formula : bool, optional (default False)
    log10M_min, log10M_max : float
    tol : float

    Returns
    -------
    M : float  [M_sun / h]
    """
    def f(log10M):
        nu_trial = nu_m(cos, z, 10.0 ** log10M,
                        use_fitting_formula=use_fitting_formula)
        return nu_trial - nu

    lo = float(log10M_min)
    hi = float(log10M_max)
    nu_lo = f(lo)
    nu_hi = f(hi)
    expand_steps = 0
    while nu_lo * nu_hi > 0 and expand_steps < 24:
        if nu_lo > 0 and nu_hi > 0:
            hi = lo
            nu_hi = nu_lo
            lo -= 1.0
            nu_lo = f(lo)
        elif nu_lo < 0 and nu_hi < 0:
            lo = hi
            nu_lo = nu_hi
            hi += 1.0
            nu_hi = f(hi)
        else:
            break
        expand_steps += 1

    if nu_lo * nu_hi > 0:
        grid = np.linspace(lo, hi, 128)
        vals = np.array([f(x) for x in grid], dtype=float)
        sign_change = np.flatnonzero(vals[:-1] * vals[1:] <= 0)
        if sign_change.size:
            i = int(sign_change[0])
            return 10.0 ** brentq(f, float(grid[i]), float(grid[i + 1]), xtol=tol)
        idx = int(np.nanargmin(np.abs(vals)))
        return 10.0 ** float(grid[idx])

    log10M_sol = brentq(f, lo, hi, xtol=tol)
    return 10.0 ** log10M_sol


# ════════════════════════════════════════════════════════════════════════════
# Logarithmic slope d ln sigma / d ln R
# ════════════════════════════════════════════════════════════════════════════

def dlnsigma_dlnR(
    cos: Cosmology,
    z: float,
    R,
    use_fitting_formula: bool = False,
    dlog10M: float = 1e-2,
):
    """
    Logarithmic slope d ln sigma(R) / d ln R at one or more Lagrangian radii R.

    Single point: Richardson-extrapolated central finite differences (O(h^4)).
    Array: numpy.gradient on the full grid (single CAMB call).

    Parameters
    ----------
    cos : Cosmology
    z : float
    R : scalar or array-like  [Mpc/h]
    use_fitting_formula : bool, optional (default False)
    dlog10M : float, optional (default 1e-2)

    Returns
    -------
    dlns_dlnR : float or ndarray
    """
    scalar_R = np.ndim(R) == 0
    R_arr = np.atleast_1d(np.asarray(R, dtype=float))

    if len(R_arr) == 1:
        # ── Single-point: Richardson-extrapolated finite difference ──
        log10M0 = np.log10((4.0 / 3.0) * np.pi * cos.rho_cb0 * R_arr[0]**3)

        def _dlnnu_dlnM(h_dex: float) -> float:
            nu_p  = nu_m(cos, z, 10.0**(log10M0 + 0.5*h_dex),
                         use_fitting_formula=use_fitting_formula)
            nu_m_ = nu_m(cos, z, 10.0**(log10M0 - 0.5*h_dex),
                         use_fitting_formula=use_fitting_formula)
            return (np.log(nu_p) - np.log(nu_m_)) / (np.log(10) * h_dex)

        d_h  = _dlnnu_dlnM(dlog10M)
        d_h2 = _dlnnu_dlnM(dlog10M / 2.0)
        slope = -3.0 * (4.0 * d_h2 - d_h) / 3.0
        return float(slope) if scalar_R else np.array([slope])

    else:
        # ── Array: gradient on the full grid (single CAMB call) ──
        M_arr = (4.0 / 3.0) * np.pi * cos.rho_cb0 * R_arr**3
        nu_arr = nu_m(cos, z, M_arr, use_fitting_formula=use_fitting_formula)
        dlnnu_dlnM = np.gradient(np.log(nu_arr), np.log(M_arr), edge_order=2)
        return -3.0 * dlnnu_dlnM
