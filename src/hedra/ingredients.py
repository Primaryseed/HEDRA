"""
hedra.ingredients — Shared halo model ingredients.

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

"""

import numpy as np

from hedra import cosmology as mycos
from hedra import halo_physics as hp
from hedra import halo_statistics as hs
from hedra import halo_profile as prof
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


def compute_arrays(cos, z):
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


def select(ingredients_arrays, z, R_id_factor=None):
    """Build the power-spectrum ingredients dict from compute_arrays output.

    Applies the log10(M) window [log_M_lo, log_M_hi], sets R_id from the
    R_id/R_vir factor, filters invalid bins, and computes f_halo / f_unr.

    ingredients_arrays : dict returned by compute_arrays(cos, z)
    z            : redshift
    R_id_factor  : R_id / (R_vir (1+z)); default ingredients_arrays['rid_factor']
                   (the rid_factor model evaluated in compute_arrays)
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

def compute_rho_tilde(ingredients, k, use_lookup=True):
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


def compute(cos, z):
    """Return the selected halo ingredients for all three spectra at redshift z."""
    return select(compute_arrays(cos, z), z)
