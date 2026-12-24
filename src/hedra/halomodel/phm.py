"""hedra.halomodel.phm — Halo-matter cross power spectrum P_hm(k).

    P_hm(k|M_obs) = P_1h + P_2h + P_hu

    model halos: halo ingredients supplied by the caller from
        `hedra.ingredients.compute(...)`, sliced to the 45-bin
        mass grid log10(M) in [11.5, 16.0] (0.1 dex), with
        R_id = rid_factor * R_vir * (1+z)  (default rid_factor = 2.0)
    P_1h(k|M_obs) = u_obs(k) / rho_cb * (1+z)^3
    P_2h(k|M_obs) = sum_j n_j rho_tilde_j(k) b_obs b_j
                    [P_hat(k) - I_xi(k; R_id_obs + R_id_j)] / rho_cb
    P_hu(k|M_obs) = F_unr_eff * b_obs * xi2P(xi_lin * Theta(r - R_id_obs))
    F_unr_eff     = max(0, b_obs - <(P_1h + P_2h)/P_lin>_{0.01<k<0.1}) / b_obs

Note on rid_factor: the default rid_factor = 2.0 is the halo-catalog cleaning
radius of the measured P_hm -- the simulation catalogs from which the
measured P_hm values are computed were cleaned with R_id = 2 R_vir (1+z).
The parameter is exposed as the explicit `rid_factor` keyword of
`phm` (and of the model-halo ingredients `_select_ingredients` /
`_phm_one_bin`).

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
from hedra.ingredients import compute_rho_tilde


def _select_ingredients(ingredients, z=None, *,
                    rid_factor=2.0):
    """Select the model-halo mass range used by Phm from shared halo ingredients.

    Apply the calibrated mass window from config and the catalog radius.
    """
    z = float(ingredients['z'] if z is None else z)
    M = np.asarray(ingredients['M'])
    logM = np.log10(M)
    mask = (logM >= cfg.LOG_M_LO) & (logM <= cfg.LOG_M_HI)
    fields = ('M', 'nhalo', 'bias', 'R_vir', 'r_s', 'rho_s', 'alpha')
    selected = {key: ingredients[key][mask] for key in fields}
    selected['z'] = z
    selected['R_id'] = rid_factor * selected['R_vir'] * (1.0 + z)
    return selected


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


def _compute_F_unr_eff(b_obs, P_1h, P_2h, P_lin, f_unr):
    """Return the nonnegative closure amplitude and effective bias for one mass."""
    if not np.all(np.isfinite(P_lin) & (P_lin > 0)):
        raise ValueError("Closure requires finite positive linear power")
    ratio = (P_1h + P_2h) / P_lin
    if not ratio.size or not np.all(np.isfinite(ratio)):
        raise ValueError("Invalid halo power in the closure window")
    coupling = max(0.0, b_obs - float(np.mean(ratio))) / b_obs
    return coupling, coupling / f_unr if f_unr > 0 else np.nan


def _phm_one_bin(cos, z, k, ingredients, rho_tilde_model, P_hat, amp_r0, P_lin_k,
                 r_lin, xi_lin, M_obs, rid_factor, f_unr, n_k, closure):
    """P_hm components for one observed halo bin. Returns dict or None."""
    k = np.asarray(k, dtype=float)
    rho_cb = float(cos.rho_cb(z))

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
    Ixi = hs.compute_I_xi(k[:n_k], R_ex, amp_r0)
    if len(k) > n_k:
        # Match the default lookup resolution, which depends on max(kR).
        fixed = hs.compute_I_xi(cfg.K_HM, R_ex, amp_r0)
        Ixi = np.vstack((Ixi, fixed[closure]))
    b1b2 = b_obs * ingredients['bias']
    P_hh_cross = b1b2[np.newaxis, :] * (P_hat[:, np.newaxis] - Ixi)
    P_2h = np.sum(ingredients['nhalo'][:, np.newaxis] * rho_tilde_model
                  * P_hh_cross.T, axis=0) / rho_cb

    ok_r = np.isfinite(r_lin) & np.isfinite(xi_lin) & (r_lin > 0)
    xi_hu_excl = np.where(r_lin[ok_r] < R_id_obs, 0.0, xi_lin[ok_r])
    k_hu, P_hu_raw = hankl.xi2P(r_lin[ok_r], xi_hu_excl, l=0, ext=3)
    k_hu = np.real(k_hu)
    P_hu_raw = np.real(P_hu_raw)
    ok_hu = np.isfinite(k_hu) & np.isfinite(P_hu_raw) & (k_hu > 0)
    P_hu_excl = np.interp(k[:n_k], k_hu[ok_hu], P_hu_raw[ok_hu])

    idx = closure if len(k) == n_k else slice(n_k, None)
    F_unr_eff, b_unr = _compute_F_unr_eff(
        b_obs, P_1h[idx], P_2h[idx], P_lin_k, f_unr)
    P_1h, P_2h = P_1h[:n_k], P_2h[:n_k]
    P_hu = F_unr_eff * b_obs * P_hu_excl

    return {'P_1h': P_1h, 'P_2h': P_2h, 'P_hu': P_hu,
            'Phm': P_1h + P_2h + P_hu,
            'b_obs': b_obs, 'b_unr': b_unr, 'F_unr_eff': F_unr_eff}


def phm(k, ingredients, cos, z, M_obs, *,
                   rid_factor=2.0, hh_backend='spt', bridge_amp_norm='spt',
                   bridge_r_switch=8.0, f_unr_k_win=(1e-2, 1e-1)):
    """Halo-matter cross power spectrum P_hm(k) for observed halo bins.

    Parameters
    ----------
    k : array, optional  [h/Mpc]; defaults to cfg.K_HM.
    ingredients : dict from hedra.ingredients.compute()
    cos : Cosmology
    z : float
    M_obs : array-like (n_obs,)
        Mean halo masses of the observed bins [M_sun / h].
    rid_factor : float
        R_id = rid_factor * R_vir * (1+z); default 2.0 = the halo-catalog
        cleaning radius of the measured P_hm (the simulation catalogs used
        for the measured P_hm were cleaned with R_id = 2 R_vir (1+z)).
    hh_backend, bridge_amp_norm : PT backend and xi for the bridge amplitude
        (defaults 'spt').
    bridge_r_switch : float
        Bridge switch radius [Mpc/h] (default 8.0).
    f_unr_k_win : tuple
        Open output window for the closure estimate (default 0.01 to 0.1).
        Fall back to config.K_HM if the output misses the window.

    Returns
    -------
    dict with k, P_1h, P_2h, P_hu, Phm (each (n_obs, n_k)), b_obs,
    F_unr_eff and effective b_unr per mass, and scalar f_unr.
    b_unr is undefined (NaN) for nonpositive f_unr.
    """
    if k is None:
        k = cfg.K_HM
    k = np.asarray(k, dtype=float)
    M_obs = np.atleast_1d(np.asarray(M_obs, dtype=float))
    n_obs = len(M_obs)
    n_k = len(k)

    if 'z' not in ingredients or not np.isclose(float(ingredients['z']), float(z)):
        raise ValueError("ingredients['z'] must match z")
    f_unr = float(ingredients['f_unr'])
    output_k = k
    lo, hi = f_unr_k_win
    closure = (k > lo) & (k < hi)
    if not np.any(closure):
        # Keep existing predictions when the caller samples the window.
        closure = (cfg.K_HM > lo) & (cfg.K_HM < hi)
        if not np.any(closure):
            raise ValueError("Closure window contains no output or config.K_HM samples")
        k = np.concatenate((k, cfg.K_HM[closure]))

    # Select the model-halo range required for this spectrum.
    ingredients = _select_ingredients(ingredients, z, rid_factor=rid_factor)

    # 2-halo backbone (upgrades the CAMB table to kmax = 50 h via P_lin)
    r_xi, xi_backend = pt.compute_xi_backend(cos, z, backend=hh_backend)
    amp_r0 = hs.compute_bridge_amp(cos, z, norm=bridge_amp_norm,
                                    r_switch=bridge_r_switch)
    P_backend = pt.interp_backend_power(cos, z, output_k, hh_backend)
    if len(k) > n_k:
        reference = pt.interp_backend_power(cos, z, cfg.K_HM, hh_backend)
        P_backend = np.concatenate((P_backend, reference[closure]))
    P_hat, _ = hs.compute_P_eff_linnorm(k, P_backend, r_xi, xi_backend, amp_r0,
                                          r_switch=bridge_r_switch)
    linear_grid = cfg.K_HM if len(k) > n_k else output_k
    P_lin_k = pt.interp_linear_power(cos, z, linear_grid, kmax_factor=5.0)[closure]
    rho_tilde_model = compute_rho_tilde(ingredients, k)
    r_lin, xi_lin = pt.compute_xi_backend(cos, z, 'linear')

    out = {key: np.full((n_obs, n_k), np.nan)
           for key in ('P_1h', 'P_2h', 'P_hu', 'Phm')}
    b_obs = np.full(n_obs, np.nan)
    b_unr = np.full(n_obs, np.nan)
    F_unr_eff = np.full(n_obs, np.nan)
    for ib in range(n_obs):
        M_i = float(M_obs[ib])
        if not (np.isfinite(M_i) and M_i > 0):
            continue
        r = _phm_one_bin(cos, z, k, ingredients, rho_tilde_model, P_hat, amp_r0, P_lin_k,
                        r_lin, xi_lin, M_i, rid_factor, f_unr, n_k, closure)
        if r is None:
            continue
        for key in out:
            out[key][ib] = r[key]
        b_unr[ib] = r['b_unr']
        b_obs[ib] = r['b_obs']
        F_unr_eff[ib] = r['F_unr_eff']

    res = {'z': float(z), 'k': output_k, 'M_obs': M_obs, 'f_unr': f_unr,
           'b_obs': b_obs, 'b_unr': b_unr, 'F_unr_eff': F_unr_eff}
    res.update(out)
    return res
