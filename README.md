# hedra

HEDRA halo-model toolkit: matter power spectrum P_mm, halo–matter cross
spectrum P_hm and halo auto spectrum P_hh from the halo model with a
constant spherical-collapse threshold.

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

state_arrays = halomodel_Pmm.compute_state_arrays(cos, z)
rf    = halomodel_Pmm.rid_factor(cos, z)
state = halomodel_Pmm.state_slice(state_arrays, z, rf)
res   = halomodel_Pmm.halo_model_pk(k, state, cos, z)
```

`res` holds the individual components `P_1h`, `P_2h`, `P_hu`, `P_uu`,
`P_sub` and their total `P_tot = P_1h + P_2h + P_hu + P_uu + P_sub`, plus
`P_lin`, `A_sub` and diagnostics.  The subhalo 1-halo term (`hedra.subhalo`)
is part of the model total; its ingredients follow the paper (Sec. 4.2)
SHMF.  See the `halomodel_Pmm` docstrings for the ingredient definitions
and function keyword options.

## Halo–matter cross P_hm

```python
from hedra import halomodel_Phm
res = halomodel_Phm.halo_model_phm(cos, z, M_obs)   # M_obs: mean masses of the observed bins
res['P_1h'], res['P_2h'], res['P_hu'], res['Phm']    # each (n_obs, n_k)
```

`P_hm = P_1h + P_2h + P_hu` for the observed halo bins; all options are
function keyword arguments (see `halo_model_phm` docstring).

## Halo auto P_hh

```python
from hedra import halomodel_Phh
res = halomodel_Phh.halo_model_phh(cos, z, M_obs)   # M_obs: mean masses of the observed bins
res['Phh'], res['bhh'], res['R_ex'], res['nu_ein'], res['M_ein']
```

`P_hh` for the observed halo bins; the bias ingredient
`halomodel_Phh.BHH_PARAMS` is used only for the halo auto-power amplitude
(see `halo_model_phh` docstring).

## Demo

`validation/v00_demo.ipynb` is a minimal end-to-end demo for the Planck 2018
cosmology at five redshifts (z = 0, 0.5, 1, 2, 3): it initialises hedra from
inline Planck 2018 parameters, builds the Einasto FT lookup, and shows
`halomodel_Pmm.halo_model_pk` (`P_tot`) against the measured P_mm for all
five redshifts, and `halomodel_Phm.halo_model_phm` /
`halomodel_Phh.halo_model_phh` (+ model shot noise) against the measured
P_hm / P_hh at z = 0.5 (six observed halo-mass bins).  The measured data are
packed in `validation/v00_ic0_data.npz`.

## CAMB table caching

`Cosmology.Pk_cb` grows a shared CAMB results table whose k_max increases
with call history.  The demo notebook builds a fresh `set_cosmos` per
snapshot and clears the `perturbation` module-level caches (keyed by
cosmology token + z, they would otherwise persist across calls), so each
slice starts from the initial table.

## Modules

| module | purpose |
|---|---|
| `cosmology` | background, linear P(k), sigma(M), growth, neff |
| `halo_physics` | spherical collapse, peak heights, mass definitions |
| `halo_profile` | Einasto/NFW profiles, c_model/alpha_model, Einasto FT lookup |
| `halo_statistics` | f/bias, HRD (xihh, P_hrd), I_xi, bridge helpers |
| `perturbation` | PT backends (linear xi, one-loop SPT, k-space interpolation) |
| `halomodel_Pmm` | halo state, 1h / 2h / hu / uu / subhalo assembly + P_mm |
| `halomodel_Phm` | halo–matter cross power spectrum P_hm (1h/2h/hu) for observed halo bins |
| `halomodel_Phh` | halo auto power spectrum P_hh with the b_hh bias ingredient (auto-power only) |
| `subhalo` | subhalo 1-halo (SHMF) term and amplitude |
| `config` | model constants and default grids |

See `CHANGELOG.md` for version history.
