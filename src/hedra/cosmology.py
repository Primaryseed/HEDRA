"""
hedra.cosmology
------------------
Linear universe module: background cosmology, power spectrum, sigma(M),
linear growth, effective spectral index, and cross-variance.

This module contains the background cosmology, linear power spectrum,
sigma(M), linear growth, effective spectral index and cross-variance.
It knows nothing about halos.

Usage
-----
    from hedra import cosmology as mycos

    cos = mycos.set_cosmos(
        Omegab=0.049, Omegac=0.2621, H0=67.66,
        sigma8=None, As=2.1e-9, ns=0.9665,
    )

    # Background
    print(cos.Om(z=0.5))
    print(cos.Ez(z=0.5))

    # Linear growth
    D = mycos.get_growth_factor(cos, z=0.5)
    alpha_eff = mycos.alpha_eff(cos, z=0.5)

    # Effective spectral index
    n = mycos.neff(cos, z=0, M=1e14)

    # Cross-variance
    s = mycos.sigma_cross(R1, R2, q, Pk_callable)
"""

import camb
import numpy as np
from typing import Optional
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import interp1d
import scipy.integrate as integrate

import hedra.constants as const
from hedra import utils


# ════════════════════════════════════════════════════════════════════════════
# Module-level cache
# ════════════════════════════════════════════════════════════════════════════
_pars    = None   # camb.CAMBparams
_results = None   # camb.CAMBdata
_cosmos  = None   # Cosmology instance


# ════════════════════════════════════════════════════════════════════════════
# Scale factor / redshift conversions
# ════════════════════════════════════════════════════════════════════════════
def a_to_z(a: float) -> float:
    """Convert scale factor a to redshift z.  z = 1/a - 1"""
    return -1.0 + 1.0 / a

def z_to_a(z: float) -> float:
    """Convert redshift z to scale factor a.  a = 1/(1+z)"""
    return 1.0 / (1.0 + z)


# ════════════════════════════════════════════════════════════════════════════
# Cosmology class
# ════════════════════════════════════════════════════════════════════════════
class Cosmology:
    """
    A CAMB-based cosmology query class.

    Obtain an instance via set_cosmos() + get_cosmos() rather than
    instantiating this class directly.

    Attributes (scalar quantities evaluated at z=0)
    ------------------------------------------------
    H0, h, ns, As, sigma8
    Ob0, Ocdm0, Om0, Onu0, Ok0, Ode0
    Ocb0                                 Ob0 + Ocdm0 (no neutrinos)
    rho_c0, rho_b0, rho_cdm0, rho_m0    units: M_sun h^2 / Mpc^3
    rho_cb0                              Ocb0 * rho_c0 (no neutrinos)
    w0, wa

    Methods (accept a scalar or array-like redshift z)
    --------------------------------------------------
    Hz(z)         Hubble parameter [km/s/Mpc]
    Ez(z)         Dimensionless Hubble ratio H(z)/H0
    rho_c(z)      Critical density [M_sun h^2 / Mpc^3]
    Ob(z)         Baryon density parameter
    Ocdm(z)       Cold dark matter density parameter
    Om(z)         Total matter density parameter (baryons + CDM + neutrinos)
    Ocb(z)        CDM + baryon density parameter (no neutrinos)
    Onu(z)        Massive neutrino density parameter
    Ode(z)        Dark energy density parameter
    rho_b(z)      Baryon mass density [M_sun h^2 / Mpc^3]
    rho_cdm(z)    CDM mass density [M_sun h^2 / Mpc^3]
    rho_m(z)      Total matter mass density [M_sun h^2 / Mpc^3]
    rho_cb(z)     CDM + baryon mass density [M_sun h^2 / Mpc^3]
    chi(z)        Comoving distance [Mpc/h]
    Pk(z)         Linear total matter power spectrum
    Pk_cb(z)      Linear CDM+baryon power spectrum (no neutrinos)
    sigma8_at(z)  sigma8 evaluated at each requested redshift
    sigmaM(z, M)  Linear rms density fluctuation sigma(M, z)
    precompute_redshifts(redshifts)
                  Pre-compute power spectra at multiple redshifts in one CAMB
                  call so that subsequent sigmaM calls hit the cache.
    summary()     Print a formatted summary of the cosmological parameters
    """

    def __init__(self, pars: camb.CAMBparams, results: camb.CAMBdata):
        self._pars    = pars
        self._results = results

        # ── Fundamental scalar parameters ────────────────────────────────
        self.H0     = pars.H0
        self.h      = pars.H0 / 100.0
        self.ns     = pars.InitPower.ns
        self.As     = pars.InitPower.As
        self.sigma8 = float(results.get_sigma8_0())
        self.w0     = pars.DarkEnergy.w
        self.wa     = pars.DarkEnergy.wa

        # ── z=0 density parameters ───────────────────────────────────────
        self.Ob0    = pars.ombh2  / self.h**2
        self.Ocdm0  = pars.omch2  / self.h**2
        self.Onu0   = pars.omnuh2 / self.h**2
        self.Ok0    = pars.omk
        self.Om0    = self.Ob0 + self.Ocdm0 + self.Onu0
        _Orad0      = (results.get_Omega('photon',  z=0) +
                       results.get_Omega('neutrino', z=0))
        self.Ode0   = 1.0 - self.Om0 - self.Ok0 - _Orad0

        # ── z=0 mass densities  [M_sun h^2 / Mpc^3] ─────────────────────
        self.rho_c0   = const.RHO_CRIT_0_MPC3
        self.rho_b0   = self.Ob0   * self.rho_c0
        self.rho_cdm0 = self.Ocdm0 * self.rho_c0
        self.rho_m0   = self.Om0   * self.rho_c0

        # ── cb-only (CDM + baryons, no neutrinos) ── for halo physics ──
        self.Ocb0    = self.Ob0 + self.Ocdm0
        self.rho_cb0 = self.Ocb0 * self.rho_c0

    # ── Internal helpers ─────────────────────────────────────────────────
    def _arr(self, z):
        """Convert z to a 1-D ndarray; also return whether the input was scalar."""
        scalar = np.ndim(z) == 0
        return np.atleast_1d(np.asarray(z, dtype=float)), scalar

    def _squeeze(self, arr, scalar):
        """Return a Python float for scalar input, or an ndarray for array input."""
        return float(arr[0]) if scalar else arr

    # ── Hubble parameter ─────────────────────────────────────────────────
    def Hz(self, z):
        """H(z)  [km/s/Mpc]"""
        z, s = self._arr(z)
        out = self._results.h_of_z(z) * const.C_KMS
        return self._squeeze(out, s)

    def Ez(self, z):
        """Dimensionless Hubble ratio E(z) = H(z) / H0"""
        return self.Hz(z) / self.H0

    # ── Critical density ─────────────────────────────────────────────────
    def rho_c(self, z):
        """Critical density [M_sun h^2 / Mpc^3],  rho_c(z) = rho_c0 * E(z)^2"""
        return self.rho_c0 * self.Ez(z)**2

    # ── Density parameters Omega(z) ──────────────────────────────────────
    def Ob(self, z):
        """Baryon density parameter Omega_b(z)"""
        z, s = self._arr(z)
        out = np.array([self._results.get_Omega('baryon', z=zi) for zi in z])
        return self._squeeze(out, s)

    def Ocdm(self, z):
        """Cold dark matter density parameter Omega_cdm(z)"""
        z, s = self._arr(z)
        out = np.array([self._results.get_Omega('cdm', z=zi) for zi in z])
        return self._squeeze(out, s)

    def Onu(self, z):
        """Massive neutrino density parameter Omega_nu(z)"""
        z, s = self._arr(z)
        out = np.array([self._results.get_Omega('nu', z=zi) for zi in z])
        return self._squeeze(out, s)

    def Om(self, z):
        """Total matter density parameter Omega_m(z) = Ob + Ocdm + Onu"""
        return self.Ob(z) + self.Ocdm(z) + self.Onu(z)

    def Ode(self, z):
        """Dark energy density parameter Omega_de(z)"""
        z, s = self._arr(z)
        out = np.array([self._results.get_Omega('de', z=zi) for zi in z])
        return self._squeeze(out, s)

    # ── Mass densities  [M_sun h^2 / Mpc^3] ─────────────────────────────
    def rho_b(self, z):
        """Baryon mass density  [M_sun h^2 / Mpc^3]"""
        return self.Ob(z) * self.rho_c(z)

    def rho_cdm(self, z):
        """Cold dark matter mass density  [M_sun h^2 / Mpc^3]"""
        return self.Ocdm(z) * self.rho_c(z)

    def rho_m(self, z):
        """Total matter mass density  [M_sun h^2 / Mpc^3]"""
        return self.Om(z) * self.rho_c(z)

    def Ocb(self, z):
        """CDM + baryon density parameter Omega_cb(z), excluding neutrinos."""
        return self.Ob(z) + self.Ocdm(z)

    def rho_cb(self, z):
        """CDM + baryon mass density [M_sun h^2 / Mpc^3], excluding neutrinos."""
        return self.Ocb(z) * self.rho_c(z)

    # ── Distance ─────────────────────────────────────────────────────────
    def chi(self, z):
        """Comoving radial distance  [Mpc/h]"""
        z, s = self._arr(z)
        out = self._results.comoving_radial_distance(z) * self.h
        return self._squeeze(out, s)

    # ── Power spectrum ───────────────────────────────────────────────────
    def Pk(self, z=0.0, minkh=1e-4, maxkh=10.0, npoints=200):
        """
        Linear matter power spectrum.

        Parameters
        ----------
        z            : redshift (scalar)
        minkh, maxkh : wavenumber range  [h/Mpc]
        npoints      : number of sampling points

        Returns
        -------
        kh   : ndarray  [h/Mpc]
        Pkz  : ndarray  [(Mpc/h)^3]
        """
        pars = self._pars
        pars.set_matter_power(redshifts=[float(z)], kmax=maxkh * self.h)
        res = camb.get_results(pars)
        kh, _, Pk_arr = res.get_matter_power_spectrum(
            minkh=minkh, maxkh=maxkh, npoints=npoints
        )
        return kh, Pk_arr[0]

    def Pk_cb(self, z=0.0, minkh=1e-4, maxkh=10.0, npoints=200):
        """
        Linear CDM+baryon power spectrum P_cb(k), excluding neutrinos.

        Parameters / Returns same as Pk().
        """
        z_f = float(z)
        need_kmax = maxkh * self.h
        cached_z = getattr(self, '_pk_redshifts', set())
        cached_kmax = getattr(self, '_pk_kmax', 0.0)
        if z_f in cached_z and cached_kmax >= need_kmax:
            res = self._results
        else:
            zs = sorted({z_f} | cached_z | {0.0}, reverse=True)
            self._pars.set_matter_power(redshifts=zs, kmax=need_kmax)
            self._results = camb.get_results(self._pars)
            self._pk_redshifts = set(zs)
            self._pk_kmax = need_kmax
            res = self._results
        PK = res.get_matter_power_interpolator(
            var1=camb.model.Transfer_nonu,
            var2=camb.model.Transfer_nonu,
            hubble_units=True, k_hunit=True,
            nonlinear=False,
        )
        kh = np.logspace(np.log10(minkh), np.log10(maxkh), npoints)
        return kh, PK.P(z_f, kh)

    def sigma8_at(self, z):
        """
        Compute sigma8 at the requested redshift(s) directly via CAMB.

        Parameters
        ----------
        z : scalar or array-like redshift(s)

        Returns
        -------
        scalar or ndarray
        """
        z, s = self._arr(z)
        pars = self._pars
        redshifts = sorted(set(list(z) + [0.0]), reverse=True)
        pars.set_matter_power(redshifts=redshifts, kmax=10.0 * self.h)
        res  = camb.get_results(pars)
        s8   = res.get_sigma8()
        s8_z0 = s8[redshifts.index(0.0)]
        idx  = [redshifts.index(float(zi)) for zi in z]
        out  = s8[idx] * (self.sigma8 / s8_z0)
        return self._squeeze(out, s)

    # ── sigma(M, z) ──────────────────────────────────────────────────────
    def sigmaM(self, z, M):
        """
        Compute the linear rms density fluctuation sigma(M, z) for a halo
        of mass M at redshift z.

        Uses CAMB's get_sigmaR with the top-hat window function, excluding
        neutrino perturbations (var='delta_nonu').

        Parameters
        ----------
        z : float
            Redshift.
        M : scalar or array-like
            Halo mass  [M_sun / h].

        Returns
        -------
        sigmaR : scalar or ndarray
            Linear rms density fluctuation at the Lagrangian scale R(M).
        """
        scalar_M = np.ndim(M) == 0
        M = np.atleast_1d(np.asarray(M, dtype=float))

        # Lagrangian radius: R = (3M / (4 pi rho_cb0))^(1/3)  [cb-only, no neutrinos]
        R = (3.0 * M / (4.0 * np.pi * self.rho_cb0)) ** (1.0 / 3.0)

        z_f         = float(z)
        need_kmax   = 10.0 * self.h
        cached_z    = getattr(self, '_pk_redshifts', set())
        cached_kmax = getattr(self, '_pk_kmax', 0.0)

        if z_f in cached_z and cached_kmax >= need_kmax:
            sorted_zs = sorted(cached_z, reverse=True)
            z_idx     = sorted_zs.index(z_f)
            res       = self._results
        else:
            new_zs = sorted({z_f} | cached_z | {0.0}, reverse=True)
            self._pars.set_matter_power(redshifts=new_zs, kmax=need_kmax)
            self._results      = camb.get_results(self._pars)
            self._pk_redshifts = set(new_zs)
            self._pk_kmax      = need_kmax
            res   = self._results
            z_idx = new_zs.index(z_f)

        sigmaR = res.get_sigmaR(
            R            = list(R),
            z_indices    = [z_idx],
            hubble_units = True,
            var1         = 'delta_nonu',
            var2         = 'delta_nonu',
        )[0]
        sigmaR = np.asarray(sigmaR)

        if scalar_M:
            return float(sigmaR[0])
        return sigmaR

    def precompute_redshifts(self, redshifts) -> None:
        """
        Pre-compute matter power spectra at multiple redshifts in a single
        CAMB call and cache the results.

        Parameters
        ----------
        redshifts : array-like
            Redshifts to pre-compute.  z=0 is added automatically.
        """
        zs        = sorted(set(list(redshifts) + [0.0]), reverse=True)
        need_kmax = 10.0 * self.h
        self._pars.set_matter_power(redshifts=zs, kmax=need_kmax)
        self._results      = camb.get_results(self._pars)
        self._pk_redshifts = set(zs)
        self._pk_kmax      = need_kmax

    # ── Summary ──────────────────────────────────────────────────────────
    def summary(self):
        """Print a formatted table of the current cosmological parameters."""
        lines = [
            "╔══════════════════════════════════════════╗",
            "║           HEDRA  Cosmology               ║",
            "╠══════════════════════════════════════════╣",
            f"║  H0       = {self.H0:>10.4f}  km/s/Mpc     ║",
            f"║  h        = {self.h:>10.6f}               ║",
            f"║  Omega_b  = {self.Ob0:>10.6f}               ║",
            f"║  Omega_c  = {self.Ocdm0:>10.6f}               ║",
            f"║  Omega_nu = {self.Onu0:>10.6f}               ║",
            f"║  Omega_m  = {self.Om0:>10.6f}               ║",
            f"║  Omega_de = {self.Ode0:>10.6f}               ║",
            f"║  ns       = {self.ns:>10.6f}               ║",
            f"║  As       = {self.As:>10.4e}               ║",
            f"║  sigma8   = {self.sigma8:>10.6f}               ║",
            f"║  w0       = {self.w0:>10.4f}               ║",
            f"║  wa       = {self.wa:>10.4f}               ║",
            "╚══════════════════════════════════════════╝",
        ]
        print("\n".join(lines))

    def __repr__(self):
        return (
            f"Cosmology(H0={self.H0:.2f}, Om0={self.Om0:.4f}, "
            f"Ode0={self.Ode0:.4f}, sigma8={self.sigma8:.4f}, ns={self.ns:.4f})"
        )


# ════════════════════════════════════════════════════════════════════════════
# Module-level cosmology functions
# ════════════════════════════════════════════════════════════════════════════

def set_cosmos(
    Omegab: float,
    Omegac: float,
    H0:     float,
    ns:     float,
    sigma8: Optional[float] = None,
    As:     Optional[float] = None,
    w:      float = -1.0,
    wa:     float = 0.0,
    mnu:    float = 0.06,
    num_massive_neutrinos: int = 1,
    nnu:    float = 3.046,
    Tcmb:   float = 2.7255,
    minkh:  float = 1e-4,
    maxkh:  float = 10.0,
    npoints: int  = 200,
    z_list: Optional[list] = None,
) -> Cosmology:
    """
    Configure the global cosmology and return a cached Cosmology instance.

    Exactly one of sigma8 or As must be supplied:
      - As=None     -> sigma8 mode: As is rescaled automatically to match
                       the requested sigma8 value.
      - sigma8=None -> direct mode: the supplied As is used as-is.

    Parameters
    ----------
    Omegab  : baryon density parameter (not multiplied by h^2)
    Omegac  : cold dark matter density parameter (not multiplied by h^2)
    H0      : Hubble constant [km/s/Mpc]
    ns      : scalar spectral index
    sigma8  : RMS matter fluctuation amplitude at 8 Mpc/h  (set As=None)
    As      : primordial scalar amplitude (e.g. 2.1e-9)
    w       : dark energy equation-of-state parameter w0
    wa      : dark energy equation-of-state parameter wa  (w(a) = w0 + wa*(1-a))
    mnu     : sum of neutrino masses [eV]
    num_massive_neutrinos : number of massive neutrino species
    nnu     : effective number of relativistic species
    Tcmb    : CMB temperature [K]
    minkh, maxkh, npoints : matter power spectrum k range [h/Mpc] and sampling
    z_list  : list of float, optional
        Redshifts to pre-compute power spectra for.

    Returns
    -------
    Cosmology
    """
    global _pars, _results, _cosmos

    if (sigma8 is None) == (As is None):
        raise ValueError("Provide exactly one of sigma8 or As (not both, not neither).")

    h     = H0 / 100.0
    ombh2 = Omegab * h**2
    omch2 = Omegac * h**2

    zs = sorted(set((z_list or []) + [0.0]), reverse=True)

    def _build_pars(As_value: float) -> camb.CAMBparams:
        pars = camb.CAMBparams()
        pars.set_cosmology(
            H0    = H0,
            ombh2 = ombh2,
            omch2 = omch2,
            mnu   = mnu,
            num_massive_neutrinos = num_massive_neutrinos,
            nnu   = nnu,
            TCMB  = Tcmb,
            omk   = 0.0,
        )
        pars.InitPower.set_params(As=As_value, ns=ns)
        pars.set_dark_energy(w=w, wa=wa, dark_energy_model='ppf')
        pars.set_matter_power(
            redshifts = zs,
            kmax      = maxkh * h,
        )
        pars.NonLinear = camb.model.NonLinear_none
        pars.Want_CMB_lensing = False
        pars.DoLensing = False
        return pars

    if As is not None:
        _pars    = _build_pars(As)
        _results = camb.get_results(_pars)
    else:
        As_trial     = 2.1e-9
        res_trial    = camb.get_results(_build_pars(As_trial))
        sigma8_trial = res_trial.get_sigma8_0()
        As_rescaled  = As_trial * (sigma8 / sigma8_trial) ** 2
        _pars        = _build_pars(As_rescaled)
        _results     = camb.get_results(_pars)

        sigma8_check = _results.get_sigma8_0()
        if not np.isclose(sigma8_check, sigma8, rtol=1e-4):
            raise RuntimeError(
                f"sigma8 rescaling failed: requested {sigma8}, got {sigma8_check:.6f}"
            )

    _cosmos = Cosmology(_pars, _results)
    _cosmos._pk_redshifts = set(zs)
    _cosmos._pk_kmax      = maxkh * h
    return _cosmos


def get_cosmos() -> Cosmology:
    """Return the current Cosmology instance (requires set_cosmos() first)."""
    if _cosmos is None:
        raise RuntimeError("Call set_cosmos() first.")
    return _cosmos


def get_pars() -> camb.CAMBparams:
    """Return the underlying CAMBparams object."""
    if _pars is None:
        raise RuntimeError("Call set_cosmos() first.")
    return _pars


def get_results() -> camb.CAMBdata:
    """Return the underlying CAMBdata object."""
    if _results is None:
        raise RuntimeError("Call set_cosmos() first.")
    return _results


# ════════════════════════════════════════════════════════════════════════════
# Linear growth factor and effective linear growth rate (alpha_eff)
# ════════════════════════════════════════════════════════════════════════════

_A_INIT = 1e-6   # Initial scale factor for ODE integration
_N_A    = 256    # Scale-factor grid points


def _w_de(a: float, w0: float, wa: float) -> float:
    """Dark energy EoS:  w(a) = w0 + (1 - a) * wa."""
    return w0 + (1.0 - a) * wa


def _X_w(a: float, w0: float, wa: float) -> float:
    """
    Dark energy density evolution normalised to X(a=1) = 1:
        X(a) = a^{-3(1+w0+wa)} exp[-3 wa (1-a)]
    """
    return a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))


def _Hubble2(a, Om_m: float, Om_w: float, Om_k: float,
             w0: float, wa: float):
    """
    Squared dimensionless Hubble parameter E^2(a) = [H(a)/H0]^2,
    ignoring radiation.
    """
    return Om_m * a**-3 + Om_w * _X_w(a, w0, wa) + Om_k * a**-2


def _Omega_m_a(a, Om_m: float, Om_w: float, Om_k: float,
               w0: float, wa: float):
    """Matter density parameter at scale factor a."""
    return Om_m * a**-3 / _Hubble2(a, Om_m, Om_w, Om_k, w0, wa)


def _AH(a, Om_m: float, Om_w: float, w0: float, wa: float, Om_k: float):
    """Dimensionless acceleration parameter aH''/H0^2."""
    return -0.5 * (Om_m * a**-3
                   + (1.0 + 3.0 * _w_de(a, w0, wa)) * Om_w * _X_w(a, w0, wa))


def _extract_params(cos: Cosmology, LCDM: bool):
    """Extract (Om_m, Om_w, Om_k, w0, wa) from a Cosmology instance."""
    Om_m = cos.Om0
    if LCDM:
        return Om_m, 1.0 - Om_m, 0.0, -1.0, 0.0
    return Om_m, cos.Ode0, cos.Ok0, cos.w0, cos.wa


def get_growth_interpolator(cos: Cosmology, LCDM: bool = False) -> callable:
    """
    Solve the linear growth ODE and return a cubic interpolator D(a).

    Parameters
    ----------
    cos : Cosmology
    LCDM : bool, optional (default False)
        If True, force w0=-1, wa=0, flat cosmology.

    Returns
    -------
    g_interp : callable
        Cubic interpolator for the unnormalised growth factor D(a),
        defined on [_A_INIT, 1].
    """
    Om_m, Om_w, Om_k, w0, wa = _extract_params(cos, LCDM)

    a = np.geomspace(_A_INIT, 1.0, _N_A)

    f      = 1.0 - _Omega_m_a(_A_INIT, Om_m, Om_w, Om_k, w0, wa)
    exp    = 1.0 - 3.0 * f / 5.0
    d_init = _A_INIT ** exp
    v_init = exp * _A_INIT ** (exp - 1.0)

    def _ode(a, y):
        d, v = y
        H2   = _Hubble2(a, Om_m, Om_w, Om_k, w0, wa)
        AH   = _AH(a, Om_m, Om_w, w0, wa, Om_k)
        Om_a = _Omega_m_a(a, Om_m, Om_w, Om_k, w0, wa)
        dvda = -(2.0 + AH / H2) * v / a + 1.5 * Om_a * d / a**2
        return v, dvda

    sol = solve_ivp(
        _ode,
        t_span = (_A_INIT, 1.0),
        y0     = (d_init, v_init),
        t_eval = a,
        method = 'DOP853',
        rtol   = 1e-10,
        atol   = 1e-12,
    )
    return interp1d(a, sol.y[0], kind='cubic', assume_sorted=True)


# ── Linder approximation helpers ─────────────────────────────────────────

def _gamma_linder(w0: float, wa: float) -> float:
    """Linder (2005) growth index: gamma = 0.55 + 0.05 * (1 + w0 + wa)."""
    return 0.55 + 0.05 * (1.0 + w0 + wa)


def _growth_factor_linder(cos: Cosmology, z_arr: np.ndarray,
                          LCDM: bool) -> np.ndarray:
    """Compute D(z) via the Linder approximation."""
    Om_m, Om_w, Om_k, w0, wa = _extract_params(cos, LCDM)
    gamma = _gamma_linder(w0, wa)

    def _ln_D(a_upper: float) -> float:
        if np.isclose(a_upper, 1.0):
            return 0.0
        val, _ = quad(
            lambda a: _Omega_m_a(a, Om_m, Om_w, Om_k, w0, wa)**gamma / a,
            1.0, a_upper,
            limit=200, epsrel=1e-8,
        )
        return val

    a_arr = 1.0 / (1.0 + z_arr)
    return np.exp(np.array([_ln_D(a) for a in a_arr]))


def _alpha_eff_linder(cos: Cosmology, z_arr: np.ndarray,
                        LCDM: bool) -> np.ndarray:
    """Effective linear growth rate via the Linder approximation:
    alpha_eff(a) = Omega_m(a)^gamma."""
    Om_m, Om_w, Om_k, w0, wa = _extract_params(cos, LCDM)
    gamma = _gamma_linder(w0, wa)
    a_arr = 1.0 / (1.0 + z_arr)
    return _Omega_m_a(a_arr, Om_m, Om_w, Om_k, w0, wa) ** gamma


# ── Public growth interface ──────────────────────────────────────────────

def get_growth_factor(
    cos: Cosmology,
    z,
    method: str = 'ode',
    LCDM: bool = False,
):
    """
    Normalised linear growth factor D(z) / D(z=0).

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like
    method : 'ode' (default) or 'linder'
    LCDM : bool, optional (default False)

    Returns
    -------
    D : scalar or ndarray
    """
    scalar = np.ndim(z) == 0
    z_arr  = np.atleast_1d(np.asarray(z, dtype=float))

    if method == 'ode':
        g   = get_growth_interpolator(cos, LCDM=LCDM)
        a_arr = 1.0 / (1.0 + z_arr)
        D   = g(a_arr) / g(1.0)
    elif method == 'linder':
        D = _growth_factor_linder(cos, z_arr, LCDM)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'ode' or 'linder'.")

    return float(D[0]) if scalar else D


def alpha_eff(
    cos: Cosmology,
    z,
    method: str = 'ode',
    LCDM: bool = False,
    dlog10a: float = 1e-3,
):
    """
    Effective linear growth rate alpha_eff(z) = d ln D / d ln a.

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like
    method : 'ode' (default) or 'linder'
    LCDM : bool, optional (default False)
    dlog10a : float, optional (default 1e-3)

    Returns
    -------
    alpha_eff : scalar or ndarray
    """
    scalar = np.ndim(z) == 0
    z_arr  = np.atleast_1d(np.asarray(z, dtype=float))

    if method == 'ode':
        g     = get_growth_interpolator(cos, LCDM=LCDM)
        a_arr = 1.0 / (1.0 + z_arr)

        def _dlnD_dlna(a: float) -> float:
            def _diff(h):
                log_a  = np.log10(a)
                log_ap = log_a + 0.5 * h
                log_am = log_a - 0.5 * h

                if log_ap > 0.0:
                    lnD_0  = np.log(g(1.0))
                    lnD_h  = np.log(g(10.0 ** (-h)))
                    lnD_2h = np.log(g(10.0 ** (-2.0 * h)))
                    return (3.0*lnD_0 - 4.0*lnD_h + lnD_2h) / (2.0 * h * np.log(10))

                if log_am < np.log10(_A_INIT):
                    log_a0 = np.log10(_A_INIT)
                    lnD_0  = np.log(g(_A_INIT))
                    lnD_h  = np.log(g(10.0 ** (log_a0 + h)))
                    lnD_2h = np.log(g(10.0 ** (log_a0 + 2.0 * h)))
                    return (3.0*lnD_0 - 4.0*lnD_h + lnD_2h) / (-2.0 * h * np.log(10))

                return (np.log(g(10.0**log_ap)) - np.log(g(10.0**log_am))) / (np.log(10) * h)

            d_h  = _diff(dlog10a)
            d_h2 = _diff(dlog10a / 2.0)
            return (4.0 * d_h2 - d_h) / 3.0

        out = np.array([_dlnD_dlna(a) for a in a_arr])

    elif method == 'linder':
        out = _alpha_eff_linder(cos, z_arr, LCDM)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'ode' or 'linder'.")

    return float(out[0]) if scalar else out


def get_accumulated_growth(
    cos: Cosmology,
    z,
    LCDM: bool = False,
):
    """
    Accumulated growth factor G(a) = int_0^a D(a') / a' da'.

    Parameters
    ----------
    cos : Cosmology
    z : scalar or array-like
    LCDM : bool, optional (default False)

    Returns
    -------
    G : scalar or ndarray
    """
    g       = get_growth_interpolator(cos, LCDM=LCDM)
    G_early = g(_A_INIT)

    scalar = np.ndim(z) == 0
    z_arr  = np.atleast_1d(np.asarray(z, dtype=float))
    a_arr  = 1.0 / (1.0 + z_arr)

    G = np.array([
        quad(lambda a: g(a) / a, _A_INIT, ai)[0] + G_early
        for ai in a_arr
    ])
    return float(G[0]) if scalar else G


# ════════════════════════════════════════════════════════════════════════════
# Effective spectral index n_eff
# ════════════════════════════════════════════════════════════════════════════

_LOG10M_MIN  = 4.0
_LOG10M_MAX  = 17.0
_DLOG10M     = 0.05
_N_MBINS     = int((_LOG10M_MAX - _LOG10M_MIN) / _DLOG10M + 1)
_M_GRID      = 10.0 ** np.linspace(_LOG10M_MIN, _LOG10M_MAX, _N_MBINS)


def neff(cos: Cosmology, z: float, M) -> np.ndarray:
    """
    Effective spectral index of the linear power spectrum at mass M:

        n_eff(M) = -3 - 2 * d ln sigma / d ln R
                 = -3 - 6 * d ln sigma / d ln M

    computed using the pre-built mass grid and derivative_from_samples.

    Parameters
    ----------
    cos : Cosmology
    z : float
    M : scalar or array-like  [M_sun / h]

    Returns
    -------
    n_eff : scalar or ndarray
    """
    scalar = np.ndim(M) == 0
    M_arr  = np.atleast_1d(np.asarray(M, dtype=float))

    if np.any(M_arr < _M_GRID[0]) or np.any(M_arr > _M_GRID[-1]):
        raise ValueError(
            f"M must be in [{_M_GRID[0]:.1e}, {_M_GRID[-1]:.1e}] Msun/h. "
            f"Got min={M_arr.min():.2e}, max={M_arr.max():.2e}."
        )

    # Compute sigma on the mass grid (single CAMB call via array input)
    sigma_grid = cos.sigmaM(z, _M_GRID)

    # d ln sigma / d ln M at each requested mass via Lagrange interpolation
    ln_M_grid     = np.log(_M_GRID)
    ln_sigma_grid = np.log(sigma_grid)

    out = np.array([
        utils.derivative_from_samples(np.log(Mi), ln_M_grid, ln_sigma_grid)
        for Mi in M_arr
    ])

    # n_eff = -3 - 2 * (d ln sigma / d ln R)
    #       = -3 - 2 * (3 * d ln sigma / d ln M)      [since ln R = (1/3) ln M + const]
    #       = -3 - 6 * d ln sigma / d ln M
    n_eff_arr = -3.0 - 6.0 * out

    return float(n_eff_arr[0]) if scalar else n_eff_arr


# ════════════════════════════════════════════════════════════════════════════
# Generalised cross-variance sigma(R1, R2, q)
# ════════════════════════════════════════════════════════════════════════════

_XMIN_TK    = 1e-5   # |kR| below which the tophat uses its Taylor expansion
_EPS_SIGMAR = 1e-4   # relative tolerance for the k-space integral


def _tophat_k(x: np.ndarray) -> np.ndarray:
    """
    Fourier transform of the real-space top-hat window function.
    W(x) = 3 (sin x - x cos x) / x^3, with Taylor expansion near x=0.
    """
    return np.where(
        np.abs(x) < _XMIN_TK,
        1.0 - x**2 / 10.0,
        (3.0 / x**3) * (np.sin(x) - x * np.cos(x)),
    )


def _sigmaR_integrand(
    k: np.ndarray,
    R1: float,
    R2: float,
    q: float,
    Pk: callable,
) -> np.ndarray:
    """
    Integrand for the generalised cross-variance.
    """
    W1 = _tophat_k(k * R1)
    W2 = _tophat_k(k * R2)
    if q == 0:
        return Pk(k) * W1 * W2 * k**2
    else:
        return Pk(k) * W1 * W2 * np.sin(k * q) * k / q


def sigma_cross(
    R1,
    R2,
    q,
    Pk: callable,
    kmin: float = 0.0,
    kmax: float = np.inf,
    eps: float = _EPS_SIGMAR,
) -> np.ndarray:
    """
    Generalised cross-variance between two top-hat smoothed fields at
    radii R1 and R2, separated by displacement q:

        sigma(R1, R2, q) = sqrt[ (1/2pi^2) int P(k) W(kR1) W(kR2) f(k,q) k^2 dk ]

    Parameters
    ----------
    R1, R2 : scalar or array-like  [Mpc/h]
    q : scalar or array-like  [Mpc/h]
    Pk : callable, P(k) [(Mpc/h)^3]
    kmin, kmax : float  [h/Mpc]
    eps : float

    Returns
    -------
    sigma : ndarray
    """
    def _single(r1: float, r2: float, qq: float) -> float:
        integrand_sq, _ = integrate.quad(
            lambda k: _sigmaR_integrand(k, r1, r2, qq, Pk),
            kmin, kmax,
            epsabs=0.0,
            epsrel=eps,
        )
        return np.sqrt(integrand_sq / (2.0 * np.pi**2))

    return np.vectorize(_single)(R1, R2, q)
