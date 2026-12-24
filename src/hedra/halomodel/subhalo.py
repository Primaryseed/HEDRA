"""hedra.halomodel.subhalo — Subhalo 1-halo contribution (SHMF).

    compute_subhalo_1h(cos, ingredients, k)

Paper (Sec. 4.2) definitions:

    nbar_sub(m|M) = (A_sub / m) (M / M0) (m / M0)^(-alpha_sub)
    A_sub(z)      = [e0 + e1 w(z)] * sigma8_cb(z)^(f0 + f1 w(z)),
                    w(z) = w0 + wa z/(1+z)

compute_subhalo_1h returns the term at unit A_sub; the amplitude is
applied via a_sub(cos, z).  sigma8_cb(z) is taken directly from the hedra
Cosmology.  Per-host bin count: N_b = (A_sub / alpha_sub) (M / M0)
[(m_lo/M0)^(-alpha_sub) - (m_hi/M0)^(-alpha_sub)].
halomodel.pmm applies the amplitude and returns
P_sub = A_sub * compute_subhalo_1h, and
P_tot = P_1h + P_2h + P_hu + P_uu + P_sub (the full model P(k)).
"""

import warnings

import numpy as np
from scipy.optimize import brentq

from hedra import halo_physics as hp
from hedra import halo_profile as prof
from hedra.utils import BinToMid
from hedra.halo_profile import c_model, alpha_model
from hedra import config as cfg


def sigma8_cb(cos, z):
    """Linear cb sigma8 at redshift z, evaluated directly by the Cosmology."""
    M8 = 4.0 / 3.0 * np.pi * cos.rho_cb0 * 8.0 ** 3
    return float(cos.sigmaM(z, M8))


def a_sub(cos, z):
    """SHMF amplitude A_sub(z) multiplying the unit-amplitude P_sub_1h.

    A_sub(z) = [e0 + e1 w(z)] * sigma8_cb(z)^(f0 + f1 w(z)),
    w(z) = w0 + wa z/(1+z).
    """
    wz = float(cos.w0) + float(cos.wa) * float(z) / (1.0 + float(z))
    p = cfg.A_SUB_PL
    amp = p['e0'] + p['e1'] * wz
    beta = p['f0'] + p['f1'] * wz
    value = float(amp * sigma8_cb(cos, z) ** beta)
    if not np.isfinite(value) or value < 0:
        warnings.warn(f"Invalid A_sub={value} at z={z}. Using the unmodified fit.",
                      RuntimeWarning, stacklevel=2)
    return value


def compute_subhalo_1h(cos, ingredients, k):
    """Unit-amplitude (A_sub = 1) subhalo 1-halo term for one cosmology and redshift."""
    z = ingredients['z']
    alpha_sub = cfg.ALPHA_SUB
    M0 = cfg.M0_SUB
    M_sub_min = cfg.M_SUB_MIN

    M_host = np.full_like(ingredients['M'], np.nan)
    for i, (M_i, c_i, a_i) in enumerate(zip(ingredients['M'], ingredients['c'], ingredients['alpha'])):
        if not np.isfinite(M_i + c_i + a_i):
            continue
        halo = prof.EinastoProfile.from_mass(
            M=float(M_i), c=float(c_i), z=z, mdef='vir', cos=cos, alpha=float(a_i))
        Rvir = hp.M_to_R(cos, z, 'vir', float(M_i))
        try:
            R200c = brentq(lambda R: halo.mass_profile(R) - hp.R_to_M(cos, z, '200c', R),
                           1e-5 * Rvir, 3.0 * Rvir)
            M_host[i] = halo.mass_profile(R200c)
        except ValueError:
            pass

    invalid = (~np.isfinite(M_host) | (M_host <= 0)
               | ~np.isfinite(ingredients['nhalo']) | (ingredients['nhalo'] < 0))
    if invalid.any():
        warnings.warn(f"Skipping {invalid.sum()} of {len(M_host)} host bins at z={z} "
                      "due to invalid M200c conversion or abundance. P_sub may be incomplete.",
                      RuntimeWarning, stacklevel=2)
    ok = ~invalid & (M_host > M_sub_min)
    if not np.any(ok):
        return np.zeros(len(k))

    m_max = float(np.nanmax(M_host[ok]))
    n_sub_bins = max(1, int(np.ceil(
        np.log10(m_max / M_sub_min) * cfg.SUB_M_BINS_PER_DEX)))
    m_edges = np.logspace(np.log10(M_sub_min), np.log10(m_max), n_sub_bins + 1)
    m_sub = BinToMid(m_edges, log=True)

    m_lo = m_edges[:-1][np.newaxis, :]
    m_hi = np.minimum(m_edges[1:][np.newaxis, :], M_host[ok, np.newaxis])
    valid_sub = (M_host[ok, np.newaxis] > m_lo) & (m_hi > m_lo)
    pref = M_host[ok, np.newaxis] / M0
    N_bin = pref * ((m_lo / M0) ** (-alpha_sub)
                    - (m_hi / M0) ** (-alpha_sub)) / alpha_sub
    N_bin = np.where(valid_sub, N_bin, 0.0)
    n_sub = np.sum(ingredients['nhalo'][ok, np.newaxis] * N_bin, axis=0)

    c_sub = c_model(cos, z, m_sub)
    nu_sub = hp.nu_m(cos, z, m_sub, use_fitting_formula=False)
    alpha_ein_sub = np.asarray(alpha_model(cos, z, nu_sub, m_sub), dtype=float)
    k_prof = k * (1.0 + z)
    rho_tilde_sub = np.full((len(m_sub), len(k)), np.nan)
    for i, (m_i, c_i, a_i) in enumerate(zip(m_sub, c_sub, alpha_ein_sub)):
        if not np.isfinite(m_i + c_i + a_i):
            continue
        halo = prof.EinastoProfile.from_mass(
            M=float(m_i), c=float(c_i), z=z, mdef='200c', cos=cos, alpha=float(a_i))
        R_delta = hp.M_to_R(cos, z, '200c', float(m_i))
        rho_tilde_sub[i] = halo._fourier_truncated_grid(k_prof, R_delta)

    terms = n_sub[:, None] * rho_tilde_sub ** 2 / float(cos.rho_cb(z)) ** 2 * (1 + z) ** 3
    invalid = ~np.isfinite(terms)
    if invalid.any():
        count = invalid.any(axis=1).sum()
        warnings.warn(f"Nonfinite subhalo profile or contribution in {count} of "
                      f"{len(m_sub)} mass bins at z={z}. Skipping affected samples. "
                      "P_sub may be incomplete.", RuntimeWarning, stacklevel=2)
        terms[invalid] = np.nan
    return np.nansum(terms, axis=0)
