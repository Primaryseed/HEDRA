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
    R_vir: Bryan-Norman virial radius

Mass bins: logspace(10, 16, 61) — 60 bins at 0.1 dex spacing.

"""

import warnings

import numpy as np

from hedra import halo_physics as hp
from hedra import halo_statistics as hs
from hedra import halo_profile as prof
from hedra import config as cfg
from hedra import perturbation as pt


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
                z=float(z), mdef='vir', cos=cos,
                alpha=float(a_arr[j])).total_mass())
        except Exception:
            pass
    return out


def M_ein(cos, z, M):
    """Convert virial masses to untruncated Einasto total masses (both Msun/h).

    Accept a scalar or array. Undefined profile fits give NaN.
    """
    masses = np.asarray(M, dtype=float)
    if not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError("Virial masses must be finite and positive")
    if not masses.size:
        return masses.copy()
    # CAMB sigmaR depends on the sampled radius range. Include both
    # model-grid endpoints even for a single mass to match compute_arrays.
    grid = np.concatenate((masses.ravel(), cfg.M_MID[[0, -1]]))
    c = prof.c_model(cos, z, grid)
    nu = hp.nu_m(cos, z, grid, use_fitting_formula=False)
    alpha = prof.alpha_model(cos, z, nu, grid)
    result = _einasto_total_mass(cos, z, grid[:-2], c[:-2], alpha[:-2])
    return result.reshape(masses.shape) if masses.ndim else result.item()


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

    R_vir = hp.M_to_R(cos, z, 'vir', M_mid)

    r_s = R_vir / c_mid
    rho_s = np.full(n_bins, np.nan)
    for i in range(n_bins):
        if not np.isfinite(r_s[i] + alpha_mid[i]):
            continue
        trial = prof.EinastoProfile(r_s=float(r_s[i]), rho_s=1.0,
                                    alpha=float(alpha_mid[i]))
        rho_s[i] = float(M_mid[i]) / trial.mass_profile(float(R_vir[i]))

    return {
        'M': M_mid.copy(),
        'M_bounds': np.column_stack((M_bins[:-1], M_bins[1:])),
        'nu': np.asarray(nu_mid),
        'M_ein': M_ein_mid,
        'nu_ein': nu_ein_mid,
        'R_vir': R_vir,
        'c': c_mid,
        'alpha': alpha_mid,
        'r_s': r_s,
        'rho_s': rho_s,
        'nhalo': nhalo,
        'bias': bias,
        'dlnnu_ein': dlnnu_ein,
        'cos': cos,
        'z': float(z),
    }


def _unresolved_bias(F_unr, f_unr):
    """Signed closure bias before clipping. Undefined without unresolved mass."""
    return F_unr / f_unr if f_unr > 0 else None


def select(ingredients_arrays, z):
    """Filter model bins and recompute mass and clustering fractions.

    nhalo is the physical number density integrated over each virial mass bin.
    The mass entering both sums is the total Einasto mass.
    """
    a = ingredients_arrays
    if float(z) != a['z']:
        raise ValueError("z must match the redshift used by compute_arrays")
    logM = np.log10(a['M'])
    mask = (logM >= cfg.LOG_M_LO) & (logM <= cfg.LOG_M_HI)
    fields = ('M', 'M_bounds', 'nu', 'M_ein', 'nu_ein', 'R_vir',
              'c', 'alpha', 'r_s', 'rho_s', 'nhalo', 'bias')
    for key in (*fields, 'dlnnu_ein'):
        mask &= np.isfinite(a[key]).all(axis=-1) if key == 'M_bounds' else np.isfinite(a[key])
    mask &= (a['M_ein'] > 0) & (a['dlnnu_ein'] > 0) & (a['nhalo'] >= 0)
    ing = {key: a[key][mask] for key in fields}
    rho_cb = float(a['cos'].rho_cb(z))
    f_halo = float(np.sum(ing['nhalo'] * ing['M_ein']) / rho_cb)
    F_halo = float(np.sum(ing['nhalo'] * ing['bias'] * ing['M_ein']) / rho_cb)
    f_unr = 1.0 - f_halo
    F_unr = 1.0 - F_halo
    # Diagnostic only. Keep Pmm exclusion unchanged pending the A3.2 test.
    b_unr = _unresolved_bias(F_unr, f_unr)
    if F_unr < 0:
        warnings.warn(
            f"F_halo={F_halo!r} exceeds unity (raw F_unr={F_unr!r}, "
            f"raw b_unr={b_unr!r}). Clipping F_unr to zero leaves "
            "F_halo + F_unr above unity.",
            RuntimeWarning, stacklevel=2,
        )
        F_unr = 0.0
    ing.update(f_halo=f_halo, f_unr=f_unr,
               F_halo=F_halo, F_unr=F_unr,
               cos=a['cos'], z=a['z'])
    return ing


# ═══════════════════════════════════════════════════════════════════
# Profile Fourier transforms
# ═══════════════════════════════════════════════════════════════════

def compute_rho_tilde(ingredients, k, use_lookup=True):
    """Compute Einasto profile FT for all mass bins."""
    k = np.asarray(k, dtype=float)
    z = ingredients['z']
    k_phys = k * (1.0 + z)
    n_bins = len(ingredients['M'])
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


def _compute_p_hat(cos, z, k):
    """Shared unit spectrum, transition amplitude and underlying SPT power."""
    r, xi = pt.compute_xi_backend(cos, z, backend='spt')
    P_backend = pt.interp_backend_power(cos, z, k, 'spt')
    P_hat, A_hh = hs.unit_halo_power(k, P_backend, r, xi)
    return P_hat, A_hh, P_backend


def p_hat(cos, z, k):
    """Unit halo power in (Mpc/h)^3 before bias, exclusion and shot noise.

    Supply positive wavenumbers in h/Mpc. Return a scalar or an array
    matching k. Samples outside the underlying SPT table yield NaN.
    """
    k = np.asarray(k, dtype=float)
    if not np.all(np.isfinite(k) & (k > 0)):
        raise ValueError("k must be finite and positive")
    power, _, _ = _compute_p_hat(cos, z, k.ravel())
    return power.reshape(k.shape) if k.ndim else power.item()


def p_exc_hat(cos, z, k, R_ex):
    """Unit halo pair exclusion correction in (Mpc/h)^3, without bias.

    k (h/Mpc) and comoving R_ex (Mpc/h) are scalars or vectors.
    Output axes are radius then k, with scalar axes omitted. Evaluate
    each radius separately to match phh's grid-dependent quadrature.
    """
    k = np.asarray(k, dtype=float)
    radii = np.asarray(R_ex, dtype=float)
    if k.ndim > 1 or not k.size or not np.all(np.isfinite(k) & (k > 0)):
        raise ValueError("k must be a positive finite scalar or nonempty vector")
    if radii.ndim > 1 or not radii.size or not np.all(np.isfinite(radii) & (radii >= 0)):
        raise ValueError("R_ex must be a nonnegative finite scalar or nonempty vector")
    r, xi = pt.compute_xi_backend(cos, z, backend='spt')
    _, A_hh = hs._unit_correlation(r, xi)
    result = np.stack([hs.compute_I_xi(k.ravel(), radius, A_hh)[:, 0]
                       for radius in radii.ravel()])
    return result.reshape(radii.shape + k.shape) if k.ndim or radii.ndim else result.item()
