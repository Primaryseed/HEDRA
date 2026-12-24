"""
hedra.halo_statistics
------------------------
Halo statistics for the halo model: HMF/bias functionals, halo-halo
power spectra (r-space FFTLog), k-space exclusion terms, and the
linear-norm bridge helpers.

HMF / bias functionals
----------------------
    f                       Warren-form multiplicity function
    bias                    Warren-form PBS halo bias

HRD r-space (diagnostic)
-------------------------
    xihh                    Construct xi_hh with exclusion
    P_hrd                   xi_hh -> FFTLog -> P_hrd

k-space exclusion / bridge
--------------------------
    compute_I_xi            Power-law ξ inside exclusion FT
    compute_bridge_amp      Bridge amplitude from xi_norm(r_switch)
    compute_P_eff_linnorm   P_eff = P_backend + dP_bridge
    interp_hrd_power        r-space HRD power interpolated to k

Usage
-----
    from hedra import halo_statistics as hs

    Ixi = hs.compute_I_xi(k, R_ex_arr, amp)
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid

# numpy >= 2.0 renamed trapz -> trapezoid
if hasattr(np, 'trapezoid'):
    _trapezoid = np.trapezoid
else:
    _trapezoid = np.trapz

from hedra import perturbation as pt


# ── bridge defaults ──
BRIDGE_R0 = 4.96
BRIDGE_GAMMA = 1.58
BRIDGE_R_SWITCH = 8.0
BRIDGE_DR = 2.0


# ════════════════════════════════════════════════════════════════════════════
# HMF / bias functionals
# ════════════════════════════════════════════════════════════════════════════

def f(nu, A, a, p, b):
    nu = np.asarray(nu, dtype=float)
    x = a * nu**2
    return A * np.sqrt(2.0 * x / np.pi) * np.exp(-0.5 * x) * (1.0 + b * nu**(-2.0 * p))


def bias(nu, delta_c, a, p, b):
    nu = np.asarray(nu, dtype=float)
    delta_c = np.asarray(delta_c, dtype=float)
    x = a * nu**2
    t = b * nu**(-2.0 * p)
    return 1.0 + (x - 1.0 + 2.0 * p * t / (1.0 + t)) / delta_c


# ════════════════════════════════════════════════════════════════════════════
# HRD r-space: xihh and P_hrd
# ════════════════════════════════════════════════════════════════════════════

def xihh(r_xi, xi_mm, R_ex: float, b1b2: float):
    """Construct the halo-halo correlation function xi_hh(r).

    xi_hh(r) = -1 inside the exclusion radius, b1b2 * xi_mm(r) outside.

    Parameters
    ----------
    r_xi : ndarray  [Mpc/h]
    xi_mm : ndarray
    R_ex : float  [Mpc/h], exclusion radius
    b1b2 : float, product of halo biases

    Returns
    -------
    xi_hh : ndarray
    """
    r = np.atleast_1d(np.asarray(r_xi, dtype=float))
    return np.where(r < R_ex, -1.0, b1b2 * xi_mm)


def P_hrd(r_xi, xi_mm, R_ex: float, b1b2: float):
    """HRD power spectrum via r-space xi_hh -> FFTLog.

        P_HRD(k) = FT(xi_hh) / b1b2

    Parameters
    ----------
    r_xi : ndarray  [Mpc/h]
    xi_mm : ndarray
    R_ex : float  [Mpc/h]
    b1b2 : float

    Returns
    -------
    k : ndarray  [h/Mpc]
    P_hrd : ndarray  [(Mpc/h)^3]
    """
    import hankl

    xi_hh_arr = xihh(r_xi, xi_mm, R_ex, b1b2)
    k, P_hh = hankl.xi2P(r_xi, xi_hh_arr, l=0, ext=3)
    return k, P_hh.real / b1b2


# ════════════════════════════════════════════════════════════════════════════
# k-space exclusion term / bridge helpers
# ════════════════════════════════════════════════════════════════════════════

def compute_I_xi(
    k, R_ex, amp,
    r0: float = BRIDGE_R0,
    gamma: float = BRIDGE_GAMMA,
    N_lookup: int = 20000,
):
    """
    Fourier transform of the power-law xi inside the exclusion region:

        I_xi(k; R) = 4pi amp r0^gamma * k^{gamma-3} * F(kR)

    where F(x) = int_0^x t^{1-gamma} sin(t) dt, computed via a
    precomputed cumulative_trapezoid lookup table with analytic
    small-argument correction (kR < 0.1).

    Vectorized: k (N_k,) x R_ex (N_pairs,) -> (N_k, N_pairs).

    Parameters
    ----------
    k : ndarray (N_k,)  [h/Mpc]
    R_ex : ndarray (N_pairs,)  [Mpc/h]
    amp : float, power-law bridge amplitude (from compute_P_eff_linnorm)
    r0, gamma : power-law parameters
    N_lookup : int, lookup table resolution

    Returns
    -------
    I_xi : ndarray (N_k, N_pairs)
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    R_ex = np.atleast_1d(np.asarray(R_ex, dtype=float))

    kR = k[:, None] * R_ex[None, :]

    # Build F(x) lookup table
    x_max = float(kR.max()) * 1.1 + 1.0
    x_grid = np.linspace(0.0, x_max, N_lookup)
    dx = x_grid[1] - x_grid[0]
    mu = 1.0 - gamma
    x_safe = np.where(x_grid > 1e-12, x_grid, 1.0)
    integrand = np.where(x_grid > 1e-12, x_safe**mu * np.sin(x_safe), 0.0)
    F_table = cumulative_trapezoid(integrand, x_grid, initial=0)

    # Evaluate F(kR): linear interp for kR >= 0.1, analytic for kR < 0.1
    idx_float = kR / dx
    idx = np.clip(idx_float.astype(np.int64), 0, N_lookup - 2)
    frac = idx_float - idx
    F_lookup = F_table[idx] * (1.0 - frac) + F_table[idx + 1] * frac
    F_analytic = kR ** (3.0 - gamma) / (3.0 - gamma)
    F_vals = np.where(kR < 0.1, F_analytic, F_lookup)

    prefactor = 4.0 * np.pi * amp * r0**gamma
    k_pow = (k ** (gamma - 3.0))[:, None]

    return prefactor * k_pow * F_vals


def compute_bridge_amp(cos, z, norm='spt', r0=BRIDGE_R0,
                       gamma=BRIDGE_GAMMA, r_switch=BRIDGE_R_SWITCH):
    """Bridge amplitude from xi_norm(r_switch).

    Parameters
    ----------
    norm : str
        'spt' (default) or 'linear'; selects which xi
        is evaluated at r_switch.
    """
    r_xi, xi = pt.compute_xi_backend(cos, z, norm)
    xi_fn = interp1d(r_xi, xi, kind='cubic',
                     bounds_error=False, fill_value=0.0)
    return float(xi_fn(r_switch)) * (r_switch / r0) ** gamma


def compute_P_eff_linnorm(k, P_backend_k, r_xi, xi_r, amp_r0,
                          r0=BRIDGE_R0, gamma=BRIDGE_GAMMA,
                          r_switch=BRIDGE_R_SWITCH, dr=BRIDGE_DR):
    """P_eff = P_backend + dP_bridge using the power-law amplitude at r0."""
    k = np.asarray(k, dtype=float)
    xi_fn = interp1d(r_xi, xi_r, kind='cubic',
                     bounds_error=False, fill_value=0.0)
    r_br = np.linspace(max(float(np.nanmin(r_xi)), 0.1),
                       r_switch + 3.0 * dr, 500)
    xi_backend_br = xi_fn(r_br)
    xi_pl_br = amp_r0 * (r_br / r0) ** (-gamma)
    h_br = 0.5 * (1.0 - np.tanh((r_br - r_switch) / dr))
    delta_xi = (xi_pl_br - xi_backend_br) * h_br
    kr_br = k[:, None] * r_br[None, :]
    j0_br = np.where(kr_br > 1e-10, np.sin(kr_br) / kr_br, 1.0)
    dP = _trapezoid(4.0 * np.pi * r_br ** 2 * delta_xi * j0_br, r_br, axis=1)
    return np.asarray(P_backend_k, dtype=float) + dP, amp_r0


def interp_hrd_power(k, r_xi, xi_mm, R_ex, b1b2):
    """HRD power via r-space FFTLog, interpolated to k."""
    k_hrd, P_vals = P_hrd(r_xi, xi_mm, R_ex=float(R_ex), b1b2=float(b1b2))
    return np.interp(k, k_hrd, P_vals * float(b1b2),
                     left=P_vals[0] * float(b1b2), right=0.0)
