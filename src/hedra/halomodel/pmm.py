"""Matter power spectrum assembly, including the subhalo contribution."""

import time
import numpy as np

from hedra import config as cfg, cosmology as mycos
from hedra import halo_statistics as hs
from hedra import perturbation as pt
from . import subhalo
from hedra.ingredients import compute_rho_tilde


def _rid_factor(cos, z):
    """R_id / (R_vir (1+z)) factor."""
    Dz = float(mycos.get_growth_factor(cos, z, method='ode'))
    sig8z = cos.sigma8 * Dz
    alpha_eff = float(mycos.alpha_eff(cos, z, method='ode'))
    p = cfg.RID_PARAMS
    return (p['A0'] + p['A1'] * sig8z) + p['B0'] * np.exp(-alpha_eff / p['C0'])


# ═══════════════════════════════════════════════════════════════════
# 1-halo term
# ═══════════════════════════════════════════════════════════════════

def compute_1halo(k, ingredients, rho_tilde):
    """
    P_1h(k) = sum_i n_i * u_i(k)^2 / rho_cb^2 * (1+z)^3

    Returns (P_1h, terms).
    """
    nhalo = ingredients['nhalo']
    rho_cb = float(ingredients['cos'].rho_cb(ingredients['z']))
    z = ingredients['z']
    terms = nhalo[:, np.newaxis] * rho_tilde ** 2 / rho_cb ** 2 * (1.0 + z) ** 3
    return np.sum(terms, axis=0), terms


# ═══════════════════════════════════════════════════════════════════
# 2-halo hh term — unified k-space path
# ═══════════════════════════════════════════════════════════════════

def _build_pair_arrays(n_bins):
    idx_i, idx_j, weight = [], [], []
    for i in range(n_bins):
        for j in range(i, n_bins):
            idx_i.append(i)
            idx_j.append(j)
            weight.append(1.0 if i == j else 2.0)
    return (np.asarray(idx_i, dtype=int),
            np.asarray(idx_j, dtype=int),
            np.asarray(weight, dtype=float))


def compute_2halo(k, ingredients, rho_tilde, cos, r_xi, xi_backend, R_id,
                  hh_backend, amp_r0, r_switch=None):
    """
    2-halo term via k-space exclusion with the power-law bridge:

        P_hh = b1 b2 [P_hat(k) - I_xi(k; R_id_i + R_id_j)]

    r_switch : bridge switch radius (default: hs.BRIDGE_R_SWITCH)
    """
    k = np.asarray(k, dtype=float)
    nhalo = ingredients['nhalo']
    bias = ingredients['bias']
    rho_cb = float(ingredients['cos'].rho_cb(ingredients['z']))
    idx_i, idx_j, weight = _build_pair_arrays(len(nhalo))
    P_backend = pt.interp_backend_power(cos, ingredients['z'], k, hh_backend)

    _rs = r_switch if r_switch is not None else hs.BRIDGE_R_SWITCH
    P_hat, _ = hs.compute_P_eff_linnorm(
        k, P_backend, r_xi, xi_backend, amp_r0, r_switch=_rs)
    Ixi = hs.compute_I_xi(k, R_id[idx_i] + R_id[idx_j], amp_r0)

    b1b2_all = bias[idx_i] * bias[idx_j]
    P_hh = b1b2_all[np.newaxis, :] * (P_hat[:, np.newaxis] - Ixi)
    n_u_prod = (nhalo[idx_i, np.newaxis] * rho_tilde[idx_i]
                * nhalo[idx_j, np.newaxis] * rho_tilde[idx_j])
    pair_terms = weight[:, np.newaxis] * n_u_prod * P_hh.T / rho_cb ** 2
    P_2h = np.sum(pair_terms, axis=0)
    info = {'mode': 'kspace', 'backend': hh_backend,
            'P_raw_k': P_backend, 'P_eff': P_hat, 'bridge_amp': amp_r0,
            'n_pairs': len(idx_i)}
    return P_2h, pair_terms, info


# ═══════════════════════════════════════════════════════════════════
# Halo-unresolved cross term — r-space exclusion
# ═══════════════════════════════════════════════════════════════════

def compute_hu(k, ingredients, rho_tilde, cos, R_id, hu_backend):
    """
    P_hu(k) via r-space exclusion (FFTLog per unique R_ex).

    R_ex = R_id(M_i) for each halo bin.
    """
    nhalo = ingredients['nhalo']
    bias = ingredients['bias']
    rho_cb = float(ingredients['cos'].rho_cb(ingredients['z']))
    F_unr = ingredients['F_unr']
    z = ingredients['z']
    r_hu, xi_hu = pt.compute_xi_backend(cos, z, backend=hu_backend)

    hu_terms = []
    P_hu_cache = {}
    for i in range(len(nhalo)):
        R_ex = round(float(R_id[i]), 1)
        b_i = round(float(bias[i]), 3)
        cache_key = (hu_backend, R_ex, b_i)
        if cache_key not in P_hu_cache:
            P_hu_cache[cache_key] = hs.interp_hrd_power(
                k, r_hu, xi_hu, R_ex=R_ex, b1b2=b_i)
        term = 2.0 * F_unr * nhalo[i] * rho_tilde[i] * P_hu_cache[cache_key] / rho_cb
        hu_terms.append(term)
    hu_terms = np.asarray(hu_terms)
    P_hu = np.sum(hu_terms, axis=0)
    P_backbone = pt.interp_backend_power(cos, ingredients['z'], k, hu_backend)
    return P_hu, hu_terms, P_backbone


# ═══════════════════════════════════════════════════════════════════
# Unresolved-unresolved auto term
# ═══════════════════════════════════════════════════════════════════

def compute_uu(k, ingredients, cos, uu_backend):
    """P_uu = F_unr^2 * P_backbone."""
    P_backbone = pt.interp_backend_power(cos, ingredients['z'], k, uu_backend)
    P_uu = ingredients['F_unr'] ** 2 * P_backbone
    return P_uu, P_backbone


# ═══════════════════════════════════════════════════════════════════
# Top-level assembly
# ═══════════════════════════════════════════════════════════════════

def pmm(k, ingredients, cos, z,
                  hh_backend='spt', hu_backend='linear', uu_backend='spt',
                  bridge_amp_norm='spt',
                  bridge_r_switch=hs.BRIDGE_R_SWITCH):
    """
    Compute halo model P_mm(k).

    Parameters
    ----------
    k : ndarray [h/Mpc]
    ingredients : dict from hedra.ingredients.compute()
    cos : Cosmology
    z : float
    hh_backend, hu_backend, uu_backend : PT backends ('linear' or 'spt');
        defaults (hh/uu = spt, hu = linear).
    bridge_amp_norm : xi used for the bridge amplitude ('spt' default).
    bridge_r_switch : bridge switch radius [Mpc/h].

    Returns
    -------
    dict with P_1h, P_2h, P_hu, P_uu, P_sub, P_tot, P_lin, A_sub, and
    diagnostics.  P_sub is the subhalo 1-halo term (amplitude A_sub applied)
    and P_tot = P_1h + P_2h + P_hu + P_uu + P_sub is the full model P(k).
    """
    t0 = time.perf_counter()
    k = np.asarray(k, dtype=float)

    if float(z) != ingredients['z']:
        raise ValueError("ingredients['z'] must match z")
    R_id = float(_rid_factor(cos, z)) * ingredients['R_vir'] * (1.0 + z)
    rho_tilde = compute_rho_tilde(ingredients, k)
    r_xi, xi_backend = pt.compute_xi_backend(cos, z, backend=hh_backend)
    amp_r0 = hs.compute_bridge_amp(cos, z, norm=bridge_amp_norm,
                                    r_switch=bridge_r_switch)

    P_1h, P_1h_terms = compute_1halo(k, ingredients, rho_tilde)
    P_2h, P_2h_pairs, P_2h_info = compute_2halo(
        k, ingredients, rho_tilde, cos, r_xi, xi_backend, R_id,
        hh_backend=hh_backend, amp_r0=amp_r0, r_switch=bridge_r_switch)
    P_hu, P_hu_terms, P_hu_backbone = compute_hu(
        k, ingredients, rho_tilde, cos, R_id, hu_backend=hu_backend)
    P_uu, P_uu_backbone = compute_uu(k, ingredients, cos, uu_backend=uu_backend)

    P_lin = pt.interp_linear_power(cos, z, k)

    A_sub = subhalo.a_sub(cos, z)
    P_sub = A_sub * subhalo.compute_subhalo_1h(cos, ingredients, k)
    P_tot = P_1h + P_2h + P_hu + P_uu + P_sub

    return {
        'z': z,
        'k': k, 'ingredients': ingredients, 'rho_tilde': rho_tilde,
        'P_1h': P_1h, 'P_2h': P_2h, 'P_hu': P_hu, 'P_uu': P_uu,
        'P_sub': P_sub, 'P_tot': P_tot, 'P_lin': P_lin,
        'A_sub': A_sub,
        'P_1h_terms': P_1h_terms,
        'P_2h_pairs': P_2h_pairs, 'P_2h_info': P_2h_info,
        'P_hu_terms': P_hu_terms,
        'P_hu_backbone': P_hu_backbone, 'P_uu_backbone': P_uu_backbone,
        'bridge_amp_lin': amp_r0,
        'elapsed_s': time.perf_counter() - t0,
    }
