"""
hedra.perturbation
---------------------
Large-scale perturbation theory backends for the halo model's 2-halo term:
linear xi(r), one-loop SPT power (FASTPT), and the k-space interpolation
helpers.

All heavy computations are cached in module-level dicts.
Call clear_caches() to reset between independent runs.
"""

import numpy as np
from scipy.interpolate import interp1d

from hedra.cosmology import Cosmology


# ═══════════════════════════════════════════════════════════════════
# Module-level caches
# ═══════════════════════════════════════════════════════════════════
_XI_CACHE = {}
_LINEAR_POWER_CACHE = {}
_SPT_POWER_CACHE = {}
_BACKEND_POWER_CACHE = {}

# SPT one-loop recipe parameters
SPT_EH_N_K = 2000          # internal grid size
SPT_EH_K_CUT = 3.0         # smoothing above this k [h/Mpc]
SPT_EH_N_INTERPOLATE = 30  # moving-average kernel size
SPT_EH_P_WINDOW = [0.25, 0.25]
SPT_EH_C_WINDOW = 0.65


def clear_caches():
    """Clear all module-level caches."""
    _XI_CACHE.clear()
    _LINEAR_POWER_CACHE.clear()
    _SPT_POWER_CACHE.clear()
    _BACKEND_POWER_CACHE.clear()


def _cosmo_cache_token(cos):
    """Stable cache token for a cosmology.

    Batch jobs create many short-lived Cosmology objects. Python can reuse
    object ids, so id(cos) is not a safe cache key across different samples.
    """
    fields = (
        'H0', 'Ob0', 'Ocdm0', 'Onu0', 'Ok0', 'Ode0',
        'As', 'ns', 'w0', 'wa', 'sigma8',
    )
    return tuple(round(float(getattr(cos, name)), 14) for name in fields)


# ═══════════════════════════════════════════════════════════════════
# PT backends — r-space correlation function
# ═══════════════════════════════════════════════════════════════════

def xi_linear(cos: Cosmology, z: float,
              pk_kmax: float = 10.0, pk_npoints: int = 500):
    """
    Linear matter correlation function via CAMB + hankl FFTLog.

    Parameters
    ----------
    cos : Cosmology
    z : float
    pk_kmax, pk_npoints : P(k) sampling

    Returns
    -------
    r : ndarray  [Mpc/h]
    xi : ndarray
    """
    import hankl

    klin, plin = cos.Pk_cb(z, minkh=1e-4, maxkh=pk_kmax, npoints=pk_npoints)
    r, xi = hankl.P2xi(klin, plin, l=0, ext=3)
    return r.real, xi.real


# ═══════════════════════════════════════════════════════════════════
# PT backends — k-space power
# ═══════════════════════════════════════════════════════════════════

def _spt_one_loop_eh_style(k_target, P_lin_func,
                            n_k=None, k_cut=None,
                            n_interpolate=None):
    """One-loop P_22+P_13 computation via FASTPT (with high-k smoothing).

    Avoids high-k boundary artifacts by computing on an expanded k-grid
    (+-0.5 dex), using 3x padding for FASTPT, and applying moving-average
    smoothing above k_cut before interpolating back to k_target.

    Parameters
    ----------
    k_target : array, target k [h/Mpc]
    P_lin_func : callable, P_lin(k) -> array

    Returns
    -------
    P_1loop : array, one-loop correction (P_22 + P_13) on k_target
    """
    import fastpt as FASTPT

    if n_k is None:
        n_k = SPT_EH_N_K
    if k_cut is None:
        k_cut = SPT_EH_K_CUT
    if n_interpolate is None:
        n_interpolate = SPT_EH_N_INTERPOLATE

    k_target = np.asarray(k_target, dtype=float)
    min_k = max(np.min(k_target), 1e-4)
    max_k = np.max(k_target)

    # Expanded grid: +-0.5 dex beyond target range
    kh_interp = np.logspace(np.log10(min_k) - 0.5,
                            np.log10(max_k) + 0.5, n_k)

    # FASTPT with 3x padding and softer windows
    fpt = FASTPT.FASTPT(kh_interp, to_do=['one_loop_dd'],
                         n_pad=len(kh_interp) * 3, verbose=0)
    P_1loop = fpt.one_loop_dd(
        P_lin_func(kh_interp).copy(),
        C_window=SPT_EH_C_WINDOW,
        P_window=SPT_EH_P_WINDOW)[0]

    # Moving-average smoothing above k_cut
    filt = kh_interp > k_cut
    if np.sum(filt) > n_interpolate:
        kernel = np.ones(n_interpolate) / n_interpolate
        conv_k = np.convolve(kh_interp[filt], kernel, mode='valid')
        conv_P = np.convolve(P_1loop[filt], kernel, mode='valid')
        below = kh_interp < conv_k[0]
        combined_k = np.concatenate([kh_interp[below], conv_k])
        combined_P = np.concatenate([P_1loop[below], conv_P])
    else:
        combined_k = kh_interp
        combined_P = P_1loop

    return interp1d(combined_k, combined_P,
                    kind='cubic', bounds_error=False,
                    fill_value=0.0)(k_target)


def _compute_spt_power_kspace(cos, z, pk_kmax=10.0, pk_npoints=500):
    """One-loop SPT power. Cached."""
    key = (_cosmo_cache_token(cos), float(z), float(pk_kmax), int(pk_npoints),
           'eh_style', SPT_EH_N_K, SPT_EH_K_CUT, SPT_EH_N_INTERPOLATE)
    if key not in _SPT_POWER_CACHE:
        k_lin, P_lin = cos.Pk_cb(float(z), minkh=1e-4, maxkh=pk_kmax, npoints=pk_npoints)
        k_lin = np.asarray(k_lin, dtype=float)
        P_lin = np.asarray(P_lin, dtype=float)
        if len(k_lin) % 2 != 0:
            k_lin = k_lin[:-1]
            P_lin = P_lin[:-1]

        # Linear power interpolator for the expanded grid
        _log_k = np.log(k_lin)
        _log_P = np.log(P_lin)
        P_lin_func = lambda kk: np.exp(np.interp(np.log(kk), _log_k, _log_P))

        P_1loop = _spt_one_loop_eh_style(k_lin, P_lin_func)
        P_spt = P_lin + P_1loop

        ok = np.isfinite(k_lin) & np.isfinite(P_spt) & (k_lin > 0.0)
        order = np.argsort(k_lin[ok])
        _SPT_POWER_CACHE[key] = (k_lin[ok][order], P_spt[ok][order])
    return _SPT_POWER_CACHE[key]


def compute_spt_power_kspace(cos, z, pk_kmax=10.0, pk_npoints=500):
    """P_spt = P_lin + P_22 + P_13 via FASTPT."""
    return _compute_spt_power_kspace(cos, z, pk_kmax, pk_npoints)


# ═══════════════════════════════════════════════════════════════════
# xi(r) + P(k) interpolation per backend
# ═══════════════════════════════════════════════════════════════════

def compute_xi_backend(cos, z, backend):
    """Compute xi(r) for a PT backend ('linear' or 'spt'). Cached."""
    key = (_cosmo_cache_token(cos), float(z), backend)
    if key in _XI_CACHE:
        return _XI_CACHE[key]
    if backend == 'linear':
        r_xi, xi_mm = xi_linear(cos, z)
    elif backend == 'spt':
        import hankl
        k_spt, P_spt = compute_spt_power_kspace(cos, z)
        r_xi, xi_mm = hankl.P2xi(k_spt, P_spt, l=0, ext=3)
        r_xi = np.real(r_xi)
        xi_mm = np.real(xi_mm)
    else:
        raise ValueError(f"backend must be 'linear' or 'spt', got '{backend}'")
    r_xi = np.asarray(r_xi, dtype=float)
    xi_mm = np.asarray(xi_mm, dtype=float)
    ok = np.isfinite(r_xi) & np.isfinite(xi_mm) & (r_xi > 0.0)
    order = np.argsort(r_xi[ok])
    _XI_CACHE[key] = (r_xi[ok][order], xi_mm[ok][order])
    return _XI_CACHE[key]


def interp_power_from_table(k, k_raw, P_raw, log_interp=True):
    """Interpolate P(k) from a precomputed table."""
    k = np.asarray(k, dtype=float)
    k_raw = np.asarray(k_raw, dtype=float)
    P_raw = np.asarray(P_raw, dtype=float)
    ok = np.isfinite(k_raw) & np.isfinite(P_raw) & (k_raw > 0.0)
    if log_interp:
        ok &= P_raw > 0.0
    order = np.argsort(k_raw[ok])
    k_use = k_raw[ok][order]
    P_use = P_raw[ok][order]
    out = np.full_like(k, np.nan, dtype=float)
    in_range = (k >= k_use[0]) & (k <= k_use[-1]) & (k > 0.0)
    if log_interp:
        out[in_range] = np.exp(np.interp(
            np.log(k[in_range]), np.log(k_use), np.log(P_use)))
    else:
        out[in_range] = np.interp(k[in_range], k_use, P_use)
    return out


def interp_linear_power(cos, z, k, kmax_factor=1.05):
    """Linear P_cb(k) from CAMB. Cached.

    The P(k) table spans [min(k)/5, max(k) * kmax_factor] with 800 points.
    kmax_factor = 1.05 (default) gives a CAMB table kmax = 10.5 h for
    cfg.K_HM; halomodel_Phm uses 5.0 (kmax = 50 h).
    """
    k = np.asarray(k, dtype=float)
    kmin = max(float(np.nanmin(k[k > 0.0])) / 5.0, 1.0e-5)
    kmax = float(np.nanmax(k)) * float(kmax_factor)
    key = (_cosmo_cache_token(cos), float(z), round(kmin, 8), round(kmax, 4), 800)
    if key not in _LINEAR_POWER_CACHE:
        k_lin, P_lin = cos.Pk_cb(float(z), minkh=kmin, maxkh=kmax, npoints=800)
        _LINEAR_POWER_CACHE[key] = (
            np.asarray(k_lin, dtype=float), np.asarray(P_lin, dtype=float))
    k_lin, P_lin = _LINEAR_POWER_CACHE[key]
    return interp_power_from_table(k, k_lin, P_lin, log_interp=True)


def interp_backend_power(cos, z, k, backend):
    """Interpolate P(k) for a PT backend ('linear' or 'spt'). Cached."""
    if backend == 'linear':
        return interp_linear_power(cos, z, k)
    key = (_cosmo_cache_token(cos), float(z), backend)
    if key not in _BACKEND_POWER_CACHE:
        if backend == 'spt':
            k_raw, P_raw = compute_spt_power_kspace(cos, z)
        else:
            raise ValueError(f"backend must be 'linear' or 'spt', got '{backend}'")
        _BACKEND_POWER_CACHE[key] = (
            np.asarray(k_raw, dtype=float), np.asarray(P_raw, dtype=float))
    k_raw, P_raw = _BACKEND_POWER_CACHE[key]
    return interp_power_from_table(k, k_raw, P_raw, log_interp=False)
