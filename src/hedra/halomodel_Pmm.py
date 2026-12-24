"""
hedra.halomodel_Pmm — Halo-model P_mm power spectrum assembly.

Halo ingredients construction and selection:
    nu     = DELTA_COLLAPSE / sigma(M, z)
    c      : G(c, neff) solved at nu
    alpha  : step-form model at nu
    M_ein  : EinastoProfile.from_mass(M, c, z, mdef='vir').total_mass()
    nu_ein = DELTA_COLLAPSE / sigma(M_ein, z)
    dlnnu  : from the bin edges
    nhalo  : Warren HMF (HMF_WARREN) at nu_ein
    bias   : b1 PBS (BIAS_PBS), delta_c = DELTA_COLLAPSE
    r_s, rho_s : from c/alpha
    R_vir, R_id: Bryan-Norman; R_id/R_vir factor model

Mass bins: logspace(10, 16, 61) — 60 bins at 0.1 dex spacing.

Then 1-halo, 2-halo (k-space exclusion + linear-norm bridge),
halo-unresolved (r-space exclusion), unresolved-unresolved, subhalo
1-halo (hedra.subhalo), and top-level halo_model_pk.
"""

import time
import numpy as np

from hedra import cosmology as mycos
from hedra import halo_physics as hp
from hedra import halo_statistics as hs
from hedra import perturbation as pt
from hedra import halo_profile as prof
from hedra import subhalo
from hedra import config as cfg


# ═══════════════════════════════════════════════════════════════════
# Halo ingredients
# ═══════════════════════════════════════════════════════════════════

def _einasto_total_mass(cos, z, M, c_arr, a_arr):
    out = np.full(len(M), np.nan)
    for j in range(len(M)):
        if not (np.isfinite(c_arr[j]) and np.isfinite(a_arr[j])):
            continue
        try:
            out[j] = float(prof.EinastoProfile.from_mass(
                M=float(M[j]), c=float(c_arr[j]),
                z=float(z), mdef=cfg.MDEF, cos=cos,
                alpha=float(a_arr[j])).total_mass())
        except Exception:
            pass
    return out


def compute_ingredients_arrays(cos, z):
    """Halo ingredients arrays."""
    M_bins = cfg.M_BINS
    M_mid = cfg.M_MID
    n_bins = cfg.N_BINS

    c_mid = np.asarray(prof.c_model(cos, z, M_mid), dtype=float)
    c_edges = np.asarray(prof.c_model(cos, z, M_bins), dtype=float)
    nu_mid = hp.nu_m(cos, z, M_mid, use_fitting_formula=False)
    nu_edges = hp.nu_m(cos, z, M_bins, use_fitting_formula=False)
    alpha_mid = np.asarray(prof.alpha_model(cos, z, nu_mid, M_mid), dtype=float)
    alpha_edges = np.asarray(prof.alpha_model(cos, z, nu_edges, M_bins), dtype=float)

    M_ein_mid = _einasto_total_mass(cos, z, M_mid, c_mid, alpha_mid)
    M_ein_edges = _einasto_total_mass(cos, z, M_bins, c_edges, alpha_edges)

    nu_ein_mid = np.asarray(
        hp.nu_m(cos, z, M_ein_mid, use_fitting_formula=False), dtype=float)
    nu_ein_edges = np.asarray(
        hp.nu_m(cos, z, M_ein_edges, use_fitting_formula=False), dtype=float)
    dlnnu_ein = np.abs(np.diff(np.log(nu_ein_edges)))

    rho_cb = float(cos.rho_cb(z))
    nhalo = (hs.f(nu_ein_mid, **cfg.HMF_WARREN)
             * rho_cb * dlnnu_ein / M_ein_mid)
    bias = hs.bias(nu_ein_mid, cfg.DC, **cfg.BIAS_PBS)

    R_vir = hp.M_to_R(cos, z, cfg.MDEF, M_mid)
    R_id = 2.0 * R_vir * (1.0 + z)

    r_s = R_vir / c_mid
    rho_s = np.full(n_bins, np.nan)
    for i in range(n_bins):
        if not np.isfinite(r_s[i] + alpha_mid[i]):
            continue
        trial = prof.EinastoProfile(r_s=float(r_s[i]), rho_s=1.0,
                                    alpha=float(alpha_mid[i]))
        rho_s[i] = float(M_mid[i]) / trial.mass_profile(float(R_vir[i]))

    return {
        'c_mid': c_mid,
        'alpha_mid': alpha_mid,
        'M_ein_mid': M_ein_mid,
        'nu_ein_mid': nu_ein_mid,
        'dlnnu_ein': dlnnu_ein,
        'nhalo': nhalo,
        'bias': bias,
        'R_vir': R_vir,
        'R_id': R_id,
        'r_s': r_s,
        'rho_s': rho_s,
        'rho_cb': rho_cb,
        'rid_factor': float(rid_factor(cos, z)),
    }


def rid_factor(cos, z):
    """R_id / (R_vir (1+z)) factor."""
    Dz = float(mycos.get_growth_factor(cos, z, method='ode'))
    sig8z = cos.sigma8 * Dz
    alpha_eff = float(mycos.alpha_eff(cos, z, method='ode'))
    p = cfg.RID_PARAMS
    return (p['A0'] + p['A1'] * sig8z) + p['B0'] * np.exp(-alpha_eff / p['C0'])


def ingredients_slice(ingredients_arrays, z, R_id_factor=None):
    """Build the power-spectrum ingredients dict from compute_ingredients_arrays output.

    Applies the log10(M) window [log_M_lo, log_M_hi], sets R_id from the
    R_id/R_vir factor, filters invalid bins, and computes f_halo / f_unr.

    ingredients_arrays : dict returned by compute_ingredients_arrays(cos, z)
    z            : redshift
    R_id_factor  : R_id / (R_vir (1+z)); default ingredients_arrays['rid_factor']
                   (the rid_factor model evaluated in compute_ingredients_arrays)
    """
    if R_id_factor is None:
        R_id_factor = ingredients_arrays['rid_factor']
    M_mid = cfg.M_MID
    mask = ((np.log10(M_mid) >= cfg.LOG_M_LO) &
            (np.log10(M_mid) <= cfg.LOG_M_HI))
    ingredients = {
        'z': float(z),
        'M_mid': M_mid[mask],
        'c_mid': ingredients_arrays['c_mid'][mask],
        'alpha': ingredients_arrays['alpha_mid'][mask],
        'M_ein_mid': ingredients_arrays['M_ein_mid'][mask],
        'nu_ein_mid': ingredients_arrays['nu_ein_mid'][mask],
        'dlnnu_ein': ingredients_arrays['dlnnu_ein'][mask],
        'nhalo': ingredients_arrays['nhalo'][mask],
        'bias': ingredients_arrays['bias'][mask],
        'R_vir': ingredients_arrays['R_vir'][mask],
        'r_s': ingredients_arrays['r_s'][mask],
        'rho_s': ingredients_arrays['rho_s'][mask],
        'rho_cb': float(ingredients_arrays['rho_cb']),
    }
    ingredients['R_id'] = R_id_factor * ingredients['R_vir'] * (1.0 + z)

    valid = (np.isfinite(ingredients['M_mid'] + ingredients['c_mid'] + ingredients['M_ein_mid']
                         + ingredients['nu_ein_mid'] + ingredients['dlnnu_ein'] + ingredients['nhalo']
                         + ingredients['bias'] + ingredients['R_vir'] + ingredients['r_s']
                         + ingredients['rho_s'] + ingredients['alpha'])
             & (ingredients['M_ein_mid'] > 0) & (ingredients['dlnnu_ein'] > 0)
             & (ingredients['nhalo'] >= 0))
    for key in ['M_mid', 'c_mid', 'alpha', 'M_ein_mid', 'nu_ein_mid',
                'dlnnu_ein', 'nhalo', 'bias', 'R_vir', 'R_id', 'r_s', 'rho_s']:
        ingredients[key] = ingredients[key][valid]
    ingredients['f_halo'] = float(np.sum(ingredients['nhalo'] * ingredients['bias']
                                   * ingredients['M_ein_mid']) / ingredients['rho_cb'])
    ingredients['f_unr'] = 1.0 - ingredients['f_halo']
    return ingredients


# ═══════════════════════════════════════════════════════════════════
# Profile Fourier transforms
# ═══════════════════════════════════════════════════════════════════

def compute_rho_tilde_arr(ingredients, k, use_lookup=True):
    """Compute Einasto profile FT for all mass bins."""
    k = np.asarray(k, dtype=float)
    z = ingredients['z']
    k_phys = k * (1.0 + z)
    n_bins = len(ingredients['M_mid'])
    rho_tilde = np.zeros((n_bins, len(k)), dtype=float)
    if use_lookup:
        lut = prof.get_einasto_ft_lookup()
        for i in range(n_bins):
            rho_tilde[i] = lut.fourier(
                k_phys, r_s=ingredients['r_s'][i],
                rho_s=ingredients['rho_s'][i], alpha=ingredients['alpha'][i])
        return rho_tilde
    for i in range(n_bins):
        halo = prof.EinastoProfile(
            r_s=float(ingredients['r_s'][i]),
            rho_s=float(ingredients['rho_s'][i]),
            alpha=float(ingredients['alpha'][i]))
        rho_tilde[i] = halo.fourier(k_phys)
    return rho_tilde


# ═══════════════════════════════════════════════════════════════════
# 1-halo term
# ═══════════════════════════════════════════════════════════════════

def compute_1halo(k, ingredients, rho_tilde):
    """
    P_1h(k) = sum_i n_i * u_i(k)^2 / rho_cb^2 * (1+z)^3

    Returns (P_1h, terms).
    """
    nhalo = ingredients['nhalo']
    rho_cb = ingredients['rho_cb']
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


def compute_2halo(k, ingredients, rho_tilde, cos, r_xi, xi_mm,
                  hh_backend, amp_lin, r_switch=None):
    """
    2-halo term via k-space exclusion with the power-law bridge:

        P_hh = b1 b2 [P_eff(k) - I_xi(k; R_id_i + R_id_j)]

    r_switch : bridge switch radius (default: hs.BRIDGE_R_SWITCH)
    """
    k = np.asarray(k, dtype=float)
    nhalo = ingredients['nhalo']
    bias = ingredients['bias']
    R_id = ingredients['R_id']
    rho_cb = ingredients['rho_cb']
    idx_i, idx_j, weight = _build_pair_arrays(len(nhalo))
    P_raw_k = pt.interp_backend_power(cos, ingredients['z'], k, hh_backend)

    _rs = r_switch if r_switch is not None else hs.BRIDGE_R_SWITCH
    P_eff, amp = hs.compute_P_eff_linnorm(
        k, P_raw_k, r_xi, xi_mm, amp_lin, r_switch=_rs)
    Ixi = hs.compute_I_xi(k, R_id[idx_i] + R_id[idx_j], amp)

    b1b2_all = bias[idx_i] * bias[idx_j]
    P_hh = b1b2_all[np.newaxis, :] * (P_eff[:, np.newaxis] - Ixi)
    n_u_prod = (nhalo[idx_i, np.newaxis] * rho_tilde[idx_i]
                * nhalo[idx_j, np.newaxis] * rho_tilde[idx_j])
    pair_terms = weight[:, np.newaxis] * n_u_prod * P_hh.T / rho_cb ** 2
    P_2h = np.sum(pair_terms, axis=0)
    info = {'mode': 'kspace', 'backend': hh_backend,
            'P_raw_k': P_raw_k, 'P_eff': P_eff, 'bridge_amp': amp,
            'n_pairs': len(idx_i)}
    return P_2h, pair_terms, info


# ═══════════════════════════════════════════════════════════════════
# Halo-unresolved cross term — r-space exclusion
# ═══════════════════════════════════════════════════════════════════

def compute_hu(k, ingredients, rho_tilde, cos, hu_backend):
    """
    P_hu(k) via r-space exclusion (FFTLog per unique R_ex).

    R_ex = R_id(M_i) for each halo bin.
    """
    nhalo = ingredients['nhalo']
    bias = ingredients['bias']
    rho_cb = ingredients['rho_cb']
    f_unr = ingredients['f_unr']
    R_id = ingredients['R_id']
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
        term = 2.0 * f_unr * nhalo[i] * rho_tilde[i] * P_hu_cache[cache_key] / rho_cb
        hu_terms.append(term)
    hu_terms = np.asarray(hu_terms)
    P_hu = np.sum(hu_terms, axis=0)
    P_backbone = pt.interp_backend_power(cos, ingredients['z'], k, hu_backend)
    return P_hu, hu_terms, P_backbone


# ═══════════════════════════════════════════════════════════════════
# Unresolved-unresolved auto term
# ═══════════════════════════════════════════════════════════════════

def compute_uu(k, ingredients, cos, uu_backend):
    """P_uu = f_unr^2 * P_backbone."""
    P_backbone = pt.interp_backend_power(cos, ingredients['z'], k, uu_backend)
    P_uu = ingredients['f_unr'] ** 2 * P_backbone
    return P_uu, P_backbone


# ═══════════════════════════════════════════════════════════════════
# Top-level assembly
# ═══════════════════════════════════════════════════════════════════

def halo_model_pk(k, ingredients, cos, z,
                  hh_backend='spt', hu_backend='linear', uu_backend='spt',
                  bridge_amp_norm='spt',
                  bridge_r_switch=hs.BRIDGE_R_SWITCH):
    """
    Compute halo model P_mm(k).

    Parameters
    ----------
    k : ndarray [h/Mpc]
    ingredients : dict from halomodel_Pmm.ingredients_slice()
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

    rho_tilde = compute_rho_tilde_arr(ingredients, k)
    r_xi, xi_mm = pt.compute_xi_backend(cos, z, backend=hh_backend)
    amp_lin = hs.compute_bridge_amp(cos, z, norm=bridge_amp_norm,
                                    r_switch=bridge_r_switch)

    P_1h, P_1h_terms = compute_1halo(k, ingredients, rho_tilde)
    P_2h, P_2h_pairs, P_2h_info = compute_2halo(
        k, ingredients, rho_tilde, cos, r_xi, xi_mm,
        hh_backend=hh_backend, amp_lin=amp_lin, r_switch=bridge_r_switch)
    P_hu, P_hu_terms, P_hu_backbone = compute_hu(
        k, ingredients, rho_tilde, cos, hu_backend=hu_backend)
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
        'bridge_amp_lin': amp_lin,
        'elapsed_s': time.perf_counter() - t0,
    }
