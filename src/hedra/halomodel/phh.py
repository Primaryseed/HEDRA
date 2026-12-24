"""hedra.halomodel.phh — Halo auto power spectrum P_hh(k) with universal bias.

    P_hh(k|M_obs) = b_hh(nu_ein)^2 * [P_hat(k) - I_xi(k; R_ex)]
    R_ex = 2 * rid_factor * R_vir(M_obs) * (1+z)   (default rid_factor = 2)

P_hat is the same 2-halo backbone as P_mm / P_hm: the PT backend power
(default SPT) plus the power-law bridge (r_switch = 8 Mpc/h, amplitude
from the backend xi at r_switch); I_xi is the Fourier transform of the
power-law xi inside the exclusion radius R_ex.  The observed-halo
quantities are evaluated as one vector over the whole M_obs array:

    nu_vir    = nu_m(cos, z, M_obs, use_fitting_formula=False)
    c_obs     = c_model(cos, z, M_obs)
    alpha_obs = alpha_model(cos, z, nu_vir, M_obs)
    M_ein[i]  = EinastoProfile.from_mass(M_obs[i], c_obs[i], z, mdef='vir',
                                         cos=cos, alpha=alpha_obs[i]).total_mass()
    nu_ein    = nu_m(cos, z, M_ein, use_fitting_formula=False)
    b_hh      = bias(nu_ein, DC, **BHH_PARAMS)

Note on rid_factor: the default rid_factor = 2.0 is the halo-catalog cleaning
radius of the measured P_hh -- the simulation catalogs from which the
measured P_hh values are computed were cleaned with R_id = 2 R_vir (1+z).
The parameter is exposed as the explicit `rid_factor` keyword of
`phh`.

M_obs is the mean halo mass of each observed halo bin (an input).  Call
`perturbation.clear_caches()` between independent slices.
"""

import numpy as np

from hedra import config as cfg
from hedra import halo_physics as hp
from hedra import halo_profile as prof
from hedra import halo_statistics as hs
from hedra import perturbation as pt


# Halo auto-power bias ingredient (b_hh): Warren-PBS form evaluated at
# (nu_ein, delta_c = DC) with the sqrt(b_sq) fit parameters.
# NOTE: this bias is used here ONLY for the halo auto-power amplitude.
# It is not a replacement for the halo-matter cross bias (config.BIAS_PBS,
# used in halomodel.phm) nor for the halo-model bias inside P_mm.
BHH_PARAMS = {'a': 0.74657056, 'p': -1.19806281, 'b': 0.12409372}


def _obs_halos(cos, z, M_obs):
    """Observed-halo (nu_ein, M_ein).

    Evaluated on the whole M_obs array at once (array-nu path).
    Non-finite entries are returned as NaN.
    """
    M_obs = np.atleast_1d(np.asarray(M_obs, dtype=float))
    nu_out = np.full_like(M_obs, np.nan)
    M_out = np.full_like(M_obs, np.nan)
    if not np.any(np.isfinite(M_obs) & (M_obs > 0)):
        return {'nu_ein': nu_out, 'M_ein': M_out}

    nu_vir = np.asarray(hp.nu_m(cos, z, M_obs, use_fitting_formula=False),
                        dtype=float)
    c_obs = np.atleast_1d(np.asarray(prof.c_model(cos, z, M_obs), dtype=float))
    alpha_obs = np.ravel(np.asarray(
        prof.alpha_model(cos, z, nu_vir, M_obs), dtype=float))
    ok = (np.isfinite(M_obs) & (M_obs > 0) & np.isfinite(c_obs) & (c_obs > 0)
          & np.isfinite(alpha_obs))
    if not np.any(ok):
        return {'nu_ein': nu_out, 'M_ein': M_out}

    M_ein = np.full_like(M_obs, np.nan)
    for i in np.where(ok)[0]:
        h_obs = prof.EinastoProfile.from_mass(
            M=float(M_obs[i]), c=float(c_obs[i]), z=z, mdef='vir',
            cos=cos, alpha=float(alpha_obs[i]))
        M_ein[i] = h_obs.total_mass()

    okM = np.isfinite(M_ein) & (M_ein > 0)
    if np.any(okM):
        nu_ein = np.asarray(
            hp.nu_m(cos, z, M_ein[okM], use_fitting_formula=False),
            dtype=float)
        M_out[okM] = M_ein[okM]
        nu_out[okM] = nu_ein
    return {'nu_ein': nu_out, 'M_ein': M_out}


def phh(k, ingredients, cos, z, M_obs, rid_factor=2.0, hh_backend='spt',
                   bridge_amp_norm='spt', bridge_r_switch=8.0,
                   bhh_params=None):
    """Halo auto power spectrum P_hh(k) for observed halo bins.

    Parameters
    ----------
    ingredients : dict from hedra.ingredients.compute()
        Shared halo ingredients for the cosmology and redshift being evaluated.
    cos : Cosmology
    z : float
    M_obs : array-like (n_obs,)
        Mean halo masses of the observed bins [M_sun / h].
    k : array, optional  [h/Mpc]; default cfg.K_HM.
    rid_factor : float
        R_ex = 2 * rid_factor * R_vir * (1+z); default 2.0 (i.e.
        R_ex = 4 R_vir (1+z)) = the halo-catalog cleaning radius of the
        measured P_hh (the simulation catalogs used for the measured P_hh
        were cleaned with R_id = 2 R_vir (1+z)).
    hh_backend, bridge_amp_norm : PT backend and xi for the bridge amplitude
        (defaults 'spt').
    bridge_r_switch : float
        Bridge switch radius [Mpc/h] (default 8.0).
    bhh_params : dict, optional
        Bias parameters forwarded to halo_statistics.bias; default
        BHH_PARAMS.

    Returns
    -------
    dict with k, P_eff (P_hat, shape (n_k,)), Phh (n_obs, n_k), bhh, b_sq, R_ex, nu_ein,
    M_ein (each (n_obs)), amp (power-law amplitude at r0).
    """
    if k is None:
        k = cfg.K_HM
    if 'z' not in ingredients or not np.isclose(float(ingredients['z']), float(z)):
        raise ValueError("ingredients['z'] must match z")
    k = np.asarray(k, dtype=float)
    M_obs = np.atleast_1d(np.asarray(M_obs, dtype=float))
    if bhh_params is None:
        bhh_params = BHH_PARAMS
    n_obs, n_k = len(M_obs), len(k)

    obs = _obs_halos(cos, z, M_obs)
    nu_ein = obs['nu_ein']
    M_ein = obs['M_ein']
    bhh = np.asarray(hs.bias(nu_ein, cfg.DC, **bhh_params), dtype=float)

    # 2-halo backbone (shared P_hat for all observed bins)
    r_xi, xi_backend = pt.compute_xi_backend(cos, z, backend=hh_backend)
    amp_r0 = hs.compute_bridge_amp(cos, z, norm=bridge_amp_norm,
                                    r_switch=bridge_r_switch)
    P_backend = pt.interp_backend_power(cos, z, k, hh_backend)
    P_hat, _ = hs.compute_P_eff_linnorm(k, P_backend, r_xi, xi_backend, amp_r0,
                                          r_switch=bridge_r_switch)

    R_ex = np.full(n_obs, np.nan)
    Phh = np.full((n_obs, n_k), np.nan)
    ok = (np.isfinite(M_obs) & (M_obs > 0)
          & np.isfinite(nu_ein) & (nu_ein > 0)
          & np.isfinite(bhh) & (bhh > 0))
    idx = np.where(ok)[0]
    if idx.size:
        R_ex[idx] = 2.0 * rid_factor * hp.M_to_R(
            cos, z, 'vir', M_obs[idx]) * (1.0 + z)
        for j in idx:
            # per-bin I_xi (scalar R_ex): the lookup-table x_max depends on
            # kR.max, so it is called bin by bin
            Ixi = hs.compute_I_xi(k, R_ex[j], amp_r0)[:, 0]
            Phh[j] = bhh[j] ** 2 * (P_hat - Ixi)

    return {'z': float(z), 'k': k, 'M_obs': M_obs, 'Phh': Phh,
            'bhh': bhh, 'b_sq': bhh ** 2, 'R_ex': R_ex,
            'nu_ein': nu_ein, 'M_ein': M_ein,
            'P_eff': P_hat, 'amp': float(amp_r0)}
