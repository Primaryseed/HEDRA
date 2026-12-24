"""
hedra.halo_profile
---------------------
Single-halo internal structure: density profiles, concentration and
Einasto-shape models, and the Einasto FT lookup table.

Profile classes
---------------
    HaloProfile (ABC)
    NFWProfile
    EinastoProfile

Concentration and shape models
----------------------------------------------------
    c_model         ZH26 concentration model, nu = DELTA_COLLAPSE / sigma(M, z)
    alpha_model     Einasto shape parameter (alpha_eff-only step form)
    _G_rhs, _G_lhs, _C_z, _w_corr   G-equation helpers

Einasto FT acceleration
-----------------------
    EinastoFTLookup     universal 2D lookup table F(q, alpha)
    get_einasto_ft_lookup   module-level singleton accessor

Usage
-----
    from hedra import halo_profile as hp

    c = hp.c_model(cos, z=0, M=1e14)
    alpha = hp.alpha_model(cos, z=0, nu=2.0, M=1e14)
    ein = hp.EinastoProfile.from_mass(M=1e14, c=c, z=0, mdef='vir',
                                      cos=cos, alpha=alpha)

    # Fast Einasto FT via lookup table
    lut = hp.get_einasto_ft_lookup()
    rho_k = lut.fourier(k, r_s=0.3, rho_s=1e14, alpha=0.18)
"""

import numpy as np
from scipy.integrate import trapezoid
from abc import ABC, abstractmethod
from scipy import special as sc
from scipy.integrate import quad, quad_vec
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

from hedra.cosmology import (
    Cosmology, z_to_a, get_growth_interpolator, alpha_eff as _alpha_eff,
    neff as compute_neff,
)
from hedra import halo_physics as _hp


# ── Custom exception ─────────────────────────────────────────────────────────
class MassNotFiniteError(Exception):
    """Raised when total_mass() is called on a profile with divergent mass."""
    pass


# ════════════════════════════════════════════════════════════════════════════
# Abstract base class
# ════════════════════════════════════════════════════════════════════════════

class HaloProfile(ABC):
    """
    Abstract base class for spherically symmetric halo density profiles.

    Subclasses must implement:
        profile(r)       : density rho(r)
        mass_profile(r)  : enclosed mass M(<r)
        total_mass()     : total mass (raise MassNotFiniteError if divergent)

    Class attributes
    ----------------
    has_finite_mass : bool
    has_analytic_ft : bool
    """

    has_finite_mass: bool = True
    has_analytic_ft: bool = False

    r_s: float
    rho_s: float

    @abstractmethod
    def profile(self, r):
        """Density profile rho(r)."""

    @abstractmethod
    def mass_profile(self, r):
        """Enclosed mass M(<r)."""

    @abstractmethod
    def total_mass(self):
        """Total mass integrated to infinity."""

    def mean_density(self, r):
        """Mean density within radius r: rho_bar = 3 M(<r) / (4 pi r^3)."""
        return 3.0 * self.mass_profile(r) / (4.0 * np.pi * r**3)

    def dlog_rho_dlog_r(self, r, dlogr: float = 1e-3):
        """Logarithmic slope d ln rho / d ln r (Richardson O(h^4))."""
        scalar = np.ndim(r) == 0
        r_arr = np.atleast_1d(np.asarray(r, dtype=float))

        def _slope(ri):
            def _diff(h):
                rp = 10.0 ** (np.log10(ri) + 0.5 * h)
                rm = 10.0 ** (np.log10(ri) - 0.5 * h)
                return (np.log(self.profile(rp)) - np.log(self.profile(rm))) \
                       / (np.log(10) * h)
            d_h  = _diff(dlogr)
            d_h2 = _diff(dlogr / 2.0)
            return (4.0 * d_h2 - d_h) / 3.0

        out = np.array([_slope(ri) for ri in r_arr])
        return float(out[0]) if scalar else out

    # ── Fourier transform ────────────────────────────────────────────────────

    def fourier(self, k, r_trunc=None):
        """
        3D Fourier transform:
            rho_tilde(k) = 4pi int_0^inf rho(r) sin(kr)/(kr) r^2 dr
        """
        if not self.has_finite_mass and r_trunc is None:
            r_trunc = getattr(self, 'r_trunc', None)

        if not self.has_finite_mass and r_trunc is None:
            raise ValueError(
                f"{self.__class__.__name__} has divergent total mass. "
                "Provide r_trunc to set the integration upper limit."
            )

        scalar = np.ndim(k) == 0
        k_arr = np.atleast_1d(np.asarray(k, dtype=float))

        if self.has_analytic_ft:
            out = self._fourier_analytic(k_arr, r_trunc=r_trunc)
        else:
            out = self._fourier_numerical(k_arr, r_trunc=r_trunc)

        return float(out[0]) if scalar else out

    def _fourier_analytic(self, k, r_trunc=None):
        raise NotImplementedError

    def _fourier_numerical(self, k_arr, r_trunc=None, kmin=None):
        r_max = r_trunc if r_trunc is not None else np.inf
        kmin = kmin if kmin is not None else 1e-4 / self.r_s
        r_min = 1e-8 * self.r_s

        if r_trunc is None and len(k_arr) > 1:
            return self._fourier_quad_vec(k_arr, r_min)

        M0, _ = quad(
            lambda r: self.profile(r) * r**2,
            r_min, r_max, limit=200, epsrel=1e-6,
        )
        M0 *= 4.0 * np.pi

        def _single(ki):
            if ki <= kmin:
                return M0
            val, _ = quad(
                lambda r: self.profile(r) * r,
                r_min, r_max,
                weight='sin', wvar=ki,
                limit=200, epsrel=1e-6,
            )
            return 4.0 * np.pi / ki * val

        return np.array([_single(ki) for ki in k_arr])

    def _fourier_quad_vec(self, k_arr, r_min):
        _prof = self
        _k = k_arr

        def _integrand(r):
            rho_r2 = _prof.profile(r) * r * r
            kr = _k * r
            sinc = np.where(np.abs(kr) < 1e-10, 1.0, np.sin(kr) / kr)
            return 4.0 * np.pi * rho_r2 * sinc

        result, _ = quad_vec(_integrand, r_min, np.inf,
                             epsrel=1e-6, limit=200)
        return result

    def __repr__(self):
        return f"{self.__class__.__name__}(r_s={self.r_s}, rho_s={self.rho_s:.4e})"


# ════════════════════════════════════════════════════════════════════════════
# NFW profile
# ════════════════════════════════════════════════════════════════════════════

class NFWProfile(HaloProfile):
    """
    Navarro, Frenk & White (1996) profile:
        rho(r) = rho_s / [(r/r_s)(1 + r/r_s)^2]
    """

    has_finite_mass: bool = False
    has_analytic_ft: bool = True

    def __init__(self, r_s: float, rho_s: float, r_trunc=None):
        if r_s <= 0 or rho_s <= 0:
            raise ValueError("r_s and rho_s must be strictly positive.")
        self.r_s = r_s
        self.rho_s = rho_s
        self.r_trunc = r_trunc

    @classmethod
    def from_mass(cls, M: float, c: float, z: float, mdef: str,
                  cos: Cosmology) -> "NFWProfile":
        """Construct from halo mass, concentration, redshift, and mass def."""
        r_Delta = _hp.M_to_R(cos, z, mdef, M)
        r_s = r_Delta / c
        f_c = np.log(1.0 + c) - c / (1.0 + c)
        rho_s = M / (4.0 * np.pi * r_s**3 * f_c)
        return cls(r_s=r_s, rho_s=rho_s, r_trunc=r_Delta)

    def profile(self, r):
        x = np.asarray(r, dtype=float) / self.r_s
        return self.rho_s / (x * (1.0 + x)**2)

    def mass_profile(self, r):
        x = np.asarray(r, dtype=float) / self.r_s
        return 4.0 * np.pi * self.rho_s * self.r_s**3 * (
            np.log(1.0 + x) - x / (1.0 + x)
        )

    def total_mass(self):
        raise MassNotFiniteError(
            "NFW total mass diverges logarithmically. "
            "Use mass_profile(r_trunc) with a finite truncation radius."
        )

    def dlog_rho_dlog_r(self, r, **kwargs):
        x = np.asarray(r, dtype=float) / self.r_s
        return -(1.0 + 2.0 * x / (1.0 + x))

    def _fourier_analytic(self, k_arr, r_trunc=None, kmin=None):
        r_trunc = r_trunc if r_trunc is not None else self.r_trunc
        if r_trunc is None:
            raise ValueError("r_trunc is required for the NFW analytic FT.")

        kmin = kmin if kmin is not None else 0.1 / self.r_s
        c = r_trunc / self.r_s
        A = 4.0 * np.pi * self.rho_s * self.r_s**3
        M0 = self.mass_profile(r_trunc)

        out = np.empty_like(k_arr)
        for i, ki in enumerate(k_arr):
            if ki <= kmin:
                out[i] = M0
            else:
                krs = ki * self.r_s
                Si_hi, Ci_hi = sc.sici((1.0 + c) * krs)
                Si_lo, Ci_lo = sc.sici(krs)
                out[i] = A * (
                      np.sin(krs) * (Si_hi - Si_lo)
                    + np.cos(krs) * (Ci_hi - Ci_lo)
                    - np.sin(c * krs) / ((1.0 + c) * krs)
                )
        return out

    def __repr__(self):
        return (
            f"NFWProfile(r_s={self.r_s:.4f}, rho_s={self.rho_s:.4e}, "
            f"r_trunc={self.r_trunc})"
        )


# ════════════════════════════════════════════════════════════════════════════
# Einasto profile
# ════════════════════════════════════════════════════════════════════════════

class EinastoProfile(HaloProfile):
    """
    Einasto (1965) profile:
        rho(r) = rho_s exp(-2/alpha [(r/r_s)^alpha - 1])
    """

    has_finite_mass: bool = True
    has_analytic_ft: bool = False

    def __init__(self, r_s: float, rho_s: float, alpha: float):
        if r_s <= 0 or rho_s <= 0 or alpha <= 0:
            raise ValueError("r_s, rho_s, and alpha must be strictly positive.")
        self.r_s = r_s
        self.rho_s = rho_s
        self.alpha = alpha
        self._M_tot = self._compute_total_mass()

    @classmethod
    def from_mass(cls, M: float, c: float, z: float, mdef: str,
                  cos: Cosmology, alpha: float = 0.18) -> "EinastoProfile":
        """Construct from halo mass, concentration, mass def, and alpha."""
        r_Delta = _hp.M_to_R(cos, z, mdef, M)
        r_s = r_Delta / c
        trial = cls(r_s=r_s, rho_s=1.0, alpha=alpha)
        rho_s = M / trial.mass_profile(r_Delta)
        return cls(r_s=r_s, rho_s=rho_s, alpha=alpha)

    def _compute_total_mass(self) -> float:
        a = self.alpha
        return (
            4.0 * np.pi * self.rho_s * self.r_s**3
            / a
            / (2.0 / a) ** (3.0 / a)
            * sc.gamma(3.0 / a)
            * np.exp(2.0 / a)
        )

    def _fourier_truncated_grid(self, k, r_trunc):
        """Truncated transform on the fixed radial grid used for subhalos.

        Supply physical wavenumbers and a physical truncation radius.
        The transform retains mass units. The general fourier method uses
        adaptive quadrature instead.
        """
        r_min = max(1e-6 * self.r_s, 1e-12 * r_trunc)
        r = np.geomspace(r_min, r_trunc, 512)
        rho = self.profile(r)
        kr = k[:, None] * r[None, :]
        return trapezoid(
            4 * np.pi * rho * r ** 2 * np.sinc(kr / np.pi), r, axis=1)

    def profile(self, r):
        x = np.asarray(r, dtype=float) / self.r_s
        return self.rho_s * np.exp(-2.0 / self.alpha * (x**self.alpha - 1.0))

    def mass_profile(self, r):
        x = np.asarray(r, dtype=float) / self.r_s
        a = 3.0 / self.alpha
        t = 2.0 / self.alpha * x ** self.alpha
        return self._M_tot * sc.gammainc(a, t)

    def total_mass(self) -> float:
        return self._M_tot

    def dlog_rho_dlog_r(self, r, **kwargs):
        x = np.asarray(r, dtype=float) / self.r_s
        return -2.0 * x ** self.alpha

    def __repr__(self):
        return (
            f"EinastoProfile(r_s={self.r_s:.4f}, rho_s={self.rho_s:.4e}, "
            f"alpha={self.alpha})"
        )


# ════════════════════════════════════════════════════════════════════════════
# Einasto FT lookup table
# ════════════════════════════════════════════════════════════════════════════

class EinastoFTLookup:
    """
    Universal 2D lookup table for the dimensionless Einasto Fourier transform:

        F(q, alpha) = 4pi int_0^inf exp(-2/a*(x^a - 1)) sinc(qx) x^2 dx

    The full Einasto FT is recovered as:
        rho_tilde(k) = rho_s * r_s^3 * F(k*r_s, alpha)

    F depends only on (q, alpha) — independent of M, c, z, or cosmology.
    One table serves all halos.

    Parameters
    ----------
    alpha_min, alpha_max : float
        Range of alpha values (default [0.10, 0.45]).
    n_alpha : int
        Number of alpha grid points (default 30).
    q_min, q_max : float
        Range of q = k*r_s (default [1e-6, 1e2]).
    n_q : int
        Number of q grid points (default 200).
    """

    def __init__(self, alpha_min: float = 0.08, alpha_max: float = 0.48,
                 n_alpha: int = 40, q_min: float = 1e-6,
                 q_max: float = 1e2, n_q: int = 400):
        self.alpha_grid = np.linspace(alpha_min, alpha_max, n_alpha)
        self.q_grid = np.geomspace(q_min, q_max, n_q)
        self._log10_q_grid = np.log10(self.q_grid)

        # Build the table: F[i_alpha, i_q]
        self._F_table = self._build_table()

        # 2D cubic spline interpolator in (alpha, log10(q)) space
        self._interp = RectBivariateSpline(
            self.alpha_grid, self._log10_q_grid, self._F_table,
            kx=3, ky=3,
        )

    def _build_table(self) -> np.ndarray:
        """Compute F(q, alpha) for each alpha via quad_vec over all q."""
        F = np.zeros((len(self.alpha_grid), len(self.q_grid)))
        r_min = 1e-8
        for i, alpha in enumerate(self.alpha_grid):
            ein = EinastoProfile(r_s=1.0, rho_s=1.0, alpha=alpha)
            F[i, :] = ein._fourier_quad_vec(self.q_grid, r_min)
        return F

    def lookup(self, q, alpha):
        """
        Interpolate F(q, alpha) from the lookup table.

        Parameters
        ----------
        q : scalar or ndarray
            Dimensionless wavenumber k * r_s.
        alpha : scalar
            Einasto shape parameter.

        Returns
        -------
        F : same shape as q
        """
        scalar = np.ndim(q) == 0
        q_arr = np.atleast_1d(np.asarray(q, dtype=float))

        log10_q = np.log10(q_arr)
        F = self._interp(float(alpha), log10_q, grid=False)
        return float(F[0]) if scalar else F

    def fourier(self, k, r_s: float, rho_s: float, alpha: float):
        """
        Full Einasto FT via lookup:
            rho_tilde(k) = rho_s * r_s^3 * F(k*r_s, alpha)

        Parameters
        ----------
        k : scalar or ndarray  [h/Mpc]
        r_s : float  [Mpc/h]
        rho_s : float  [M_sun h^2 / Mpc^3]
        alpha : float

        Returns
        -------
        rho_tilde : same shape as k
        """
        q = np.asarray(k) * r_s
        F = self.lookup(q, alpha)
        return rho_s * r_s**3 * F


# ── Module-level singleton ───────────────────────────────────────────────────
_einasto_ft_lookup = None


def get_einasto_ft_lookup(**kwargs) -> EinastoFTLookup:
    """
    Return the module-level EinastoFTLookup singleton (created on first call).

    Parameters
    ----------
    **kwargs : forwarded to EinastoFTLookup() on first creation.
    """
    global _einasto_ft_lookup
    if _einasto_ft_lookup is None:
        _einasto_ft_lookup = EinastoFTLookup(**kwargs)
    return _einasto_ft_lookup


# ════════════════════════════════════════════════════════════════════════════
# Concentration / shape models
# ════════════════════════════════════════════════════════════════════════════

KAPPA = 1.64
A0 = 2.67
A1 = 1.23
B0 = 3.92
B1 = 1.30
CA = -0.19
Z_REF = 4.5


def _G_rhs(nu, neff):
    A_eff = A0 * (1.0 + A1 * (neff + 3.0))
    B_eff = B0 * (1.0 + B1 * (neff + 3.0))
    return (A_eff / nu) * (1.0 + nu**2 / B_eff)


def _G_lhs(c, neff):
    f_c = np.log(1.0 + c) - c / (1.0 + c)
    return c / f_c**((5.0 + neff) / 6.0)


def _C_z(cos, z):
    alpha_eff = float(_alpha_eff(cos, z, method="ode"))
    return 1.0 - CA * (1.0 - alpha_eff)


def _w_corr(cos, z):
    if cos.w0 == -1.0 and cos.wa == 0.0:
        return 1.0
    a = z_to_a(z)
    a_ref = z_to_a(Z_REF)
    g = get_growth_interpolator(cos, LCDM=False)
    g_lcdm = get_growth_interpolator(cos, LCDM=True)
    return (g(a_ref) / g_lcdm(a_ref)) * (g_lcdm(a) / g(a))


def c_model(cos, z, M):
    """ZH26 concentration model, nu = DELTA_COLLAPSE / sigma(M, z)."""
    scalar = np.ndim(M) == 0
    M_arr = np.atleast_1d(np.asarray(M, dtype=float))
    nu_arr = _hp.nu_m(cos, z, M_arr, use_fitting_formula=False)
    neff_arr = compute_neff(cos, z, M_arr * KAPPA**3)
    c_out = np.empty_like(M_arr)
    Cz = _C_z(cos, z)
    Fw = _w_corr(cos, z)
    for i, (nu_i, neff_i) in enumerate(zip(nu_arr, neff_arr)):
        rhs = _G_rhs(nu_i, neff_i)
        try:
            c_i = brentq(lambda c: _G_lhs(c, neff_i) - rhs, 0.1, 1000.0)
        except ValueError:
            c_i = np.nan
        c_out[i] = Cz * Fw * c_i
    return float(c_out[0]) if scalar else c_out


# alpha_model (paper Eq. 4): alpha = ALPHA_A0 + ALPHA_A1 * alpha_eff^0.5 / (1 + (nu/ALPHA_A2)^-4)
ALPHA_A0 = 0.155
ALPHA_A1 = 0.097 / 0.69   # = 0.140580 (paper prints a1 = 0.141)
ALPHA_A2 = 2.147


def alpha_model(cos, z, nu, M):
    """Einasto shape parameter alpha(nu_vir, alpha_eff) (paper Eq. 4):
    alpha = ALPHA_A0 + ALPHA_A1 * alpha_eff^0.5 / (1 + (nu/ALPHA_A2)^-4).
    """
    M_arr = np.atleast_1d(np.asarray(M, dtype=float))
    alpha_eff = float(_alpha_eff(cos, z, method="ode"))
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    step = 1.0 / (1.0 + (nu / ALPHA_A2) ** (-4.0))
    out = ALPHA_A0 + ALPHA_A1 * step * alpha_eff**0.5
    return out[: M_arr.size] if M_arr.size != out.size else out
