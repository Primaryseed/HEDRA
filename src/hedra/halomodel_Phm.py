"""hedra.halomodel_Phm — Halo-matter cross power spectrum P_hm(k).

    P_hm(k|M_obs) = P_1h + P_2h + P_hu

    model halos: halo ingredients supplied by the caller from
        `halomodel_Pmm.ingredients_slice(...)`, sliced to the 45-bin
        mass grid log10(M_mid) in [11.5, 16.0] (0.1 dex), with
        R_id = rid_factor * R_vir * (1+z)  (default rid_factor = 2.0)
    P_1h(k|M_obs) = u_obs(k) / rho_cb * (1+z)^3
    P_2h(k|M_obs) = sum_j n_j rho_tilde_j(k) b_obs b_j
                    [P_eff(k) - I_xi(k; R_id_obs + R_id_j)] / rho_cb
    P_hu(k|M_obs) = f_unr_eff * b_obs * xi2P(xi_lin * Theta(r - R_id_obs))
    f_unr_eff     = max(0, b_obs - <(P_1h + P_2h)/P_lin>_{0.01<k<0.1}) / b_obs

Note on rid_factor: the default rid_factor = 2.0 is the halo-catalog cleaning
radius of the measured P_hm -- the simulation catalogs from which the
measured P_hm values are computed were cleaned with R_id = 2 R_vir (1+z).
The parameter is exposed as the explicit `rid_factor` keyword of
`halo_model_phm` (and of the model-halo ingredients `phm_ingredients_slice` /
`phm_one_bin`).

M_obs is the mean halo mass of each observed halo bin (an input, e.g. the
measured mean halo mass).  The observed-halo quantities are evaluated
from the halo ingredients:
    c_obs = c_model(cos, z, M_obs),  alpha_obs = alpha_model(...)
    M_ein_obs = EinastoProfile.from_mass(M_obs, c_obs, mdef='vir').total_mass()
    b_obs = bias(nu_ein(M_ein_obs), DC, **BIAS_PBS)
    u_obs = Einasto FT of the virial-mass Einasto profile

CAMB table note: the ingredients are computed on the initial CAMB table
(kmax = 10 h).  The 2-halo backbone then extends the table with
`interp_linear_power(..., kmax_factor=5.0)` (kmax = 50 h), and the
observed-halo quantities are evaluated afterwards on that table.  Call
`perturbation.clear_caches()` between independent slices.
"""

import numpy as np
import hankl

from hedra import config as cfg
from hedra import halo_physics as hp
from hedra import halo_profile as prof
from hedra import halo_statistics as hs
from hedra import perturbation as pt
from hedra import halomodel_Pmm as hm


def phm_ingredients_slice(ingredients, z=None, log_M_lo=11.5, log_M_hi=16.0,
                    rid_factor=2.0):
    """Select the model-halo mass range used by Phm from shared halo ingredients.

    Applies the log10(M_mid) window [log_M_lo, log_M_hi] (default 11.5-16,
    45 bins), sets R_id = rid_factor * R_vir * (1+z) (default 2.0 = the
    halo-catalog cleaning radius of the measured P_hm), filters invalid bins.
    """
    z = float(ingredients['z'] if z is None else z)
    M_mid = np.asarray(ingredients['M_mid'])
    logM = np.log10(M_mid)
    mask = (logM >= log_M_lo) & (logM <= log_M_hi)
    ingredients_phm = {'z': z}
    for key in ('M_mid', 'nhalo', 'bias', 'R_vir', 'r_s', 'rho_s',
                'M_ein_mid', 'nu_ein_mid', 'dlnnu_ein'):
        ingredients_phm[key] = np.asarray(ingredients[key])[mask]
    alpha = ingredients['alpha'] if 'alpha' in ingredients else ingredients['alpha_mid']
    ingredients_phm['alpha'] = np.asarray(alpha)[mask]
    ingredients_phm['rho_cb'] = float(ingredients['rho_cb'])
    ingredients_phm['R_id'] = rid_factor * ingredients_phm['R_vir'] * (1.0 + z)

    valid = (np.isfinite(ingredients_phm['M_mid'] + ingredients_phm['nhalo'] + ingredients_phm['bias']
                         + ingredients_phm['R_vir'] + ingredients_phm['R_id'] + ingredients_phm['r_s']
                         + ingredients_phm['rho_s'] + ingredients_phm['alpha']
                         + ingredients_phm['M_ein_mid'] + ingredients_phm['nu_ein_mid']
                         + ingredients_phm['dlnnu_ein'])
             & (ingredients_phm['M_ein_mid'] > 0) & (ingredients_phm['dlnnu_ein'] > 0)
             & (ingredients_phm['nhalo'] >= 0))
    for key in ['M_mid', 'nhalo', 'bias', 'R_vir', 'R_id', 'r_s', 'rho_s',
                'alpha', 'M_ein_mid', 'nu_ein_mid', 'dlnnu_ein']:
        ingredients_phm[key] = ingredients_phm[key][valid]
    return ingredients_phm


def _obs_halo(cos, z, M_obs):
    """Observed-halo properties."""
    c_obs = float(prof.c_model(cos, z, float(M_obs)))
    nu_vir_obs = float(hp.nu_m(cos, z, float(M_obs), use_fitting_formula=False))
    alpha_obs = float(np.ravel(prof.alpha_model(cos, z, nu_vir_obs, float(M_obs)))[0])
    if not (np.isfinite(c_obs) and c_obs > 0 and np.isfinite(alpha_obs)):
        return None
    h_obs = prof.EinastoProfile.from_mass(
        M=float(M_obs), c=c_obs, z=z, mdef='vir', cos=cos, alpha=alpha_obs)
    M_ein_obs = h_obs.total_mass()
    nu_ein_obs = float(hp.nu_m(cos, z, M_ein_obs, use_fitting_formula=False))
    b_obs = float(hs.bias(nu_ein_obs, cfg.DC, **cfg.BIAS_PBS))
    if not (np.isfinite(b_obs) and b_obs > 0):
        return None
    R_vir = float(hp.M_to_R(cos, z, 'vir', float(M_obs)))
    return {'alpha_obs': alpha_obs, 'b_obs': b_obs,
            'R_vir': R_vir, 'h_obs': h_obs}


def phm_one_bin(cos, z, k, ingredients, rho_tilde_model, P_eff, amp, P_lin_k,
                r_lin, xi_lin, M_obs, rid_factor=2.0,
                f_unr_k_win=(1e-2, 1e-1)):
    """P_hm components for one observed halo bin. Returns dict or None."""
    k = np.asarray(k, dtype=float)
    rho_cb = ingredients['rho_cb']

    obs = _obs_halo(cos, z, M_obs)
    if obs is None:
        return None
    b_obs = obs['b_obs']
    R_id_obs = rid_factor * obs['R_vir'] * (1.0 + z)

    lut = prof.get_einasto_ft_lookup()
    u_obs = lut.fourier(k * (1.0 + z), r_s=obs['h_obs'].r_s,
                        rho_s=obs['h_obs'].rho_s, alpha=obs['alpha_obs'])
    P_1h = u_obs / rho_cb * (1.0 + z) ** 3

    R_ex = R_id_obs + ingredients['R_id']
    Ixi = hs.compute_I_xi(k, R_ex, amp)
    b1b2 = b_obs * ingredients['bias']
    P_hh_cross = b1b2[np.newaxis, :] * (P_eff[:, np.newaxis] - Ixi)
    P_2h = np.sum(ingredients['nhalo'][:, np.newaxis] * rho_tilde_model
                  * P_hh_cross.T, axis=0) / rho_cb

    ok_r = np.isfinite(r_lin) & np.isfinite(xi_lin) & (r_lin > 0)
    xi_hu_excl = np.where(r_lin[ok_r] < R_id_obs, 0.0, xi_lin[ok_r])
    k_hu, P_hu_raw = hankl.xi2P(r_lin[ok_r], xi_hu_excl, l=0, ext=3)
    k_hu = np.real(k_hu)
    P_hu_raw = np.real(P_hu_raw)
    ok_hu = np.isfinite(k_hu) & np.isfinite(P_hu_raw) & (k_hu > 0)
    P_hu_excl = np.interp(k, k_hu[ok_hu], P_hu_raw[ok_hu])

    k_win = (k > f_unr_k_win[0]) & (k < f_unr_k_win[1])
    alpha_val = float(np.nanmean(((P_2h + P_1h) / P_lin_k)[k_win]))
    f_unr_eff = max(0.0, b_obs - alpha_val) / b_obs
    P_hu = f_unr_eff * b_obs * P_hu_excl

    return {'P_1h': P_1h, 'P_2h': P_2h, 'P_hu': P_hu,
            'Phm': P_1h + P_2h + P_hu,
            'b_obs': b_obs, 'f_unr_eff': f_unr_eff}


def halo_model_phm(k, ingredients, cos, z, M_obs, log_M_lo=11.5, log_M_hi=16.0,
                   rid_factor=2.0, hh_backend='spt', bridge_amp_norm='spt',
                   bridge_r_switch=8.0, f_unr_k_win=(1e-2, 1e-1)):
    """Halo-matter cross power spectrum P_hm(k) for observed halo bins.

    Parameters
    ----------
    k : array, optional  [h/Mpc]; defaults to cfg.K_HM.
    ingredients : dict from halomodel_Pmm.ingredients_slice()
    cos : Cosmology
    z : float
    M_obs : array-like (n_obs,)
        Mean halo masses of the observed bins [M_sun / h].
    log_M_lo, log_M_hi : float
        Model-halo mass window on log10(M / (M_sun/h)); default 11.5-16.0
        (45 bins, 0.1 dex).
    rid_factor : float
        R_id = rid_factor * R_vir * (1+z); default 2.0 = the halo-catalog
        cleaning radius of the measured P_hm (the simulation catalogs used
        for the measured P_hm were cleaned with R_id = 2 R_vir (1+z)).
    hh_backend, bridge_amp_norm : PT backend and xi for the bridge amplitude
        (defaults 'spt').
    bridge_r_switch : float
        Bridge switch radius [Mpc/h] (default 8.0).
    f_unr_k_win : tuple
        k window for the auto f_unr_eff estimate (default (1e-2, 1e-1)).

    Returns
    -------
    dict with k, P_1h, P_2h, P_hu, Phm (each (n_obs, n_k)), b_obs,
    f_unr_eff (each (n_obs)).
    """
    if k is None:
        k = cfg.K_HM
    k = np.asarray(k, dtype=float)
    M_obs = np.atleast_1d(np.asarray(M_obs, dtype=float))
    n_obs = len(M_obs)
    n_k = len(k)

    if 'z' not in ingredients or not np.isclose(float(ingredients['z']), float(z)):
        raise ValueError("ingredients['z'] must match z")
    # Select the model-halo range required for this spectrum.
    ingredients = phm_ingredients_slice(ingredients, z, log_M_lo, log_M_hi, rid_factor)

    # 2-halo backbone (upgrades the CAMB table to kmax = 50 h via P_lin)
    r_xi, xi_mm = pt.compute_xi_backend(cos, z, backend=hh_backend)
    amp_lin = hs.compute_bridge_amp(cos, z, norm=bridge_amp_norm,
                                    r_switch=bridge_r_switch)
    P_raw_k = pt.interp_backend_power(cos, z, k, hh_backend)
    P_eff, amp = hs.compute_P_eff_linnorm(k, P_raw_k, r_xi, xi_mm, amp_lin,
                                          r_switch=bridge_r_switch)
    P_lin_k = pt.interp_linear_power(cos, z, k, kmax_factor=5.0)
    rho_tilde_model = hm.compute_rho_tilde_arr(ingredients, k)
    r_lin, xi_lin = pt.compute_xi_backend(cos, z, 'linear')

    out = {key: np.full((n_obs, n_k), np.nan)
           for key in ('P_1h', 'P_2h', 'P_hu', 'Phm')}
    b_obs = np.full(n_obs, np.nan)
    f_unr_eff = np.full(n_obs, np.nan)
    for ib in range(n_obs):
        M_i = float(M_obs[ib])
        if not (np.isfinite(M_i) and M_i > 0):
            continue
        r = phm_one_bin(cos, z, k, ingredients, rho_tilde_model, P_eff, amp, P_lin_k,
                        r_lin, xi_lin, M_i, rid_factor=rid_factor,
                        f_unr_k_win=f_unr_k_win)
        if r is None:
            continue
        for key in out:
            out[key][ib] = r[key]
        b_obs[ib] = r['b_obs']
        f_unr_eff[ib] = r['f_unr_eff']

    res = {'z': float(z), 'k': k, 'M_obs': M_obs,
           'b_obs': b_obs, 'f_unr_eff': f_unr_eff}
    res.update(out)
    return res
