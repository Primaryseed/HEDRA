# hedra

HEDRA halo-model toolkit: matter power spectrum P_mm, halo–matter cross
spectrum P_hm and halo auto spectrum P_hh from the halo model with a
constant collapse threshold δc = 1.686.

## Install

```bash
pip install -e .
```

Dependencies (all open-source): `numpy`, `scipy`, `camb`, `hankl` and
`fast-pt` (FAST-PT v4; import name `fastpt`).

## Quick start

hedra is a library of halo-model ingredients; the model P(k) for one
(cosmology, z) is assembled from them (lengths in Mpc/h, masses in M_sun/h):

```python
from hedra import cosmology, halomodel_Pmm, halomodel_Phm, config as cfg

cos = cosmology.set_cosmos(Omegab=0.049, Omegac=0.262, H0=67.66, sigma8=None,
                           As=2.1e-9, ns=0.9665, w=-1.0, wa=0.0, mnu=0.06,
                           z_list=[0.0])
z, k = 0.0, cfg.K_HM

# halo state (constant delta_c) and the full model P(k) (incl. subhalo term)
state_arrays = halomodel_Pmm.compute_state_arrays(cos, z)
rf    = halomodel_Pmm.rid_factor(cos, z)
state = halomodel_Pmm.state_slice(state_arrays, z, rf)
res   = halomodel_Pmm.halo_model_pk(k, state, cos, z)
res['P_tot'], res['P_sub'], res['P_nl']   # P_nl = P_tot + P_sub
```

`res` holds `P_1h, P_2h, P_hu, P_uu, P_tot, P_sub, P_nl, A_sub, P_lin` plus
diagnostics; `P_tot = P_1h + P_2h + P_hu + P_uu` (main-halo terms),
`P_sub = A_sub * compute_subhalo_1h(cos, state, k)` is the subhalo 1-halo
term (`hedra.subhalo`, amplitude `A_sub` applied), and `P_nl = P_tot +
P_sub` is the full model P(k).  `state_slice` applies the mass window
`LOG_M_LO..LOG_M_HI` (default 11.5-16, 45 bins) and the R_id factor;
`halo_model_pk` defaults are hh/uu = SPT, hu = linear, SPT-normalised
power-law bridge, r_switch = 8.  Subhalos follow the paper (Sec. 4.2) SHMF:

```
nbar_sub(m|M) = (A_sub / m) (M / M0) (m / M0)^(-alpha_sub)
A_sub(z)      = [e0 + e1 w(z)] * sigma8_cb(z)^(f0 + f1 w(z)),  w = w0 + wa z/(1+z)
```

with `ALPHA_SUB = 0.95`, `M0_SUB = M_SUB_MIN = 1e10` h^-1 Msun and
`A_SUB_PL = {e0: -0.0060, e1: -0.0622, f0: -1.3943, f1: -0.4533}` (config;
the fit-consistent coefficients: `0.0562 - 0.0622(w+1) = -0.0060 - 0.0622 w`,
exponent `-(0.9410 + 0.4533(w+1)) = -1.3943 - 0.4533 w`).  `sigma8_cb(z)` is
evaluated directly by the hedra `Cosmology`.  `P_sub = A_sub *
compute_subhalo_1h(cos, state, k)` where the unit term is
`sum_i n_i sum_b N_b(M_i) U_sub^2(k|m_b)/rho_cb^2` with
`N_b = (1/alpha_sub)(M/M0)[(m_lo/M0)^-alpha_sub - (m_hi/M0)^-alpha_sub]`
(so `A_sub` enters exactly as in the paper's `nbar_sub`).

## Halo–matter cross P_hm

```python
from hedra import halomodel_Phm
res = halomodel_Phm.halo_model_phm(cos, z, M_obs)   # M_obs: mean masses of the observed bins
res['P_1h'], res['P_2h'], res['P_hu'], res['Phm']    # each (n_obs, n_k)
```

`P_hm = P_1h + P_2h + P_hu` on the same k grid (`cfg.K_HM`), with the
constant-δc halo state on the 45-bin grid log10(M) ∈ [11.5, 16] (0.1 dex),
R_id = rid_factor · R_vir · (1+z), spt backend + spt-norm powerlaw bridge
(r_switch=8), f_unr auto, b_obs from the model (see `halomodel_Phm`
docstring); all options are function keyword defaults in `halo_model_phm`.
The default `rid_factor = 2` is the halo-catalog cleaning radius of the
measured P_hm (the simulation catalogs were cleaned with
R_id = 2 R_vir (1+z)); `rid_factor` is exposed as an explicit keyword
argument of `halo_model_phm`.

## Halo auto P_hh

```python
from hedra import halomodel_Phh
res = halomodel_Phh.halo_model_phh(cos, z, M_obs)   # M_obs: mean masses of the observed bins
res['Phh'], res['bhh'], res['R_ex'], res['nu_ein'], res['M_ein']
```

`P_hh = b_hh(nu_ein)^2 [P_eff - I_xi(k; R_ex)]` on the same k grid
(`cfg.K_HM`), R_ex = 2 · rid_factor · R_vir · (1+z) (default rid_factor = 2,
the halo-catalog cleaning radius of the measured P_hh: the simulation
catalogs were cleaned with R_id = 2 R_vir (1+z); exposed as the explicit
`rid_factor` keyword of `halo_model_phh`),
same spt backend + spt-norm powerlaw bridge (r_switch=8) backbone as
P_mm / P_hm.  The observed-halo chain is evaluated as one vector over
`M_obs` (array-nu path, constant-δc coordinate):
`nu_vir -> c, alpha -> M_ein -> nu_ein`.  The bias ingredient
`halomodel_Phh.BHH_PARAMS` (Warren-PBS) is used only for the halo
auto-power amplitude.

## Demo

`validation/v00_demo.ipynb` is a minimal end-to-end demo for the Planck 2018
cosmology at five redshifts (z = 0, 0.5, 1, 2, 3): it initialises hedra from
inline Planck 2018 parameters, builds the Einasto FT lookup, and shows
`halomodel_Pmm.halo_model_pk` (`P_nl = P_tot + P_sub`) against the measured
P_mm for all five redshifts, and `halomodel_Phm.halo_model_phm` /
`halomodel_Phh.halo_model_phh` (+ model shot noise) against the measured
P_hm / P_hh at z = 0.5 (six observed halo-mass bins).  The measured data are
packed in `validation/v00_ic0_data.npz`.

## CAMB table caching

`Cosmology.Pk_cb` grows a shared CAMB results table whose k_max increases
with call history.  The demo notebook builds a fresh `set_cosmos` per
snapshot and clears the `perturbation` module-level caches (keyed by
cosmology token + z, they would otherwise persist across calls), so each
slice starts from the initial table.

`hedra.config` holds the model constants: `DC`, `HMF_WARREN`, `BIAS_PBS`,
`RID_PARAMS`, `LOG_M_LO`, `LOG_M_HI`, `Z_LIST`, `ISNAP_ARR`, `K_HM`,
`ALPHA_SUB`, `M0_SUB`, `M_SUB_MIN`, `SUB_M_BINS_PER_DEX`, `A_SUB_PL`.

## Modules

| module | purpose |
|---|---|
| `cosmology` | background, linear P(k), sigma(M), growth, neff |
| `halo_physics` | spherical collapse, peak heights, mass definitions |
| `halo_profile` | Einasto/NFW profiles, c_model/alpha_model, Einasto FT lookup |
| `halo_statistics` | f/bias, HRD (xihh, P_hrd), I_xi, bridge helpers |
| `perturbation` | PT backends (linear xi, one-loop SPT, k-space interpolation) |
| `halomodel_Pmm` | constant-δc halo state, 1h / 2h / hu / uu / subhalo assembly + P_mm |
| `halomodel_Phm` | halo–matter cross power spectrum P_hm (1h/2h/hu) for observed halo bins |
| `halomodel_Phh` | halo auto power spectrum P_hh with the b_hh (Warren-PBS) bias ingredient (auto-power only) |
| `subhalo` | subhalo 1-halo (SHMF, unit A_sub) + A_sub(σ8_cb(z), w(z)) amplitude |
| `config` | model constants and default grids |

See `CHANGELOG.md` for version history.
