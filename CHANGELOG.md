# Changelog

## Unreleased

- Add `depletion_cat.build` for periodic halo catalogues and document how
  to use the retained sample with Phm and Phh.

- Host inputs use virial masses throughout the high-level API. Remove
  `config.MDEF` and add `ingredients.M_ein(cos, z, M)` for total Einasto mass.

- Add `ingredients.p_hat(cos, z, k)`. All spectra share the calibrated SPT
  prescription. Remove `hh_backend`, `bridge_amp_norm` and `bridge_r_switch`
  from calls. Pass Pmm backend options and Phh `bhh_params` by keyword.
- Diagnostics now use `P_hat` and `P_backend` instead of `P_eff` and `P_raw_k`.
  Replace `bridge_amp_lin`, `bridge_amp` and Phh `amp` with `A_hh`.
  Convert old amplitudes by multiplying by `(4.96 / 8)**1.58` for the
  default model. The low-level `compute_I_xi` now expects this new amplitude.

- Phm inherits both integration limits from config. Remove `log_M_lo` and
  `log_M_hi` from calls and pass optional Phm arguments by keyword.
- Warn and floor negative `F_unr` at zero while retaining the measured
  integral `F_halo`. See validation/A3.2.md for the pending exclusion test.

- **Breaking**. Existing clustering weights move from `f_halo` and `f_unr`
  to `F_halo` and `F_unr`. Lowercase keys now return mass fractions.
  The Phm diagnostic is now `F_unr_eff`.
- Drop the `_mid` suffix from array keys. Add `M_bounds`, `nu`, `cos` and
  redshift metadata. Use `cos.rho_cb(z)` for density. Only `compute_arrays`
  returns `dlnnu_ein`. Pmm now evaluates its fitted radius internally.
  The `select` argument `R_id_factor` has been removed.

- Build shared inputs with `ingredients.compute(cos, z)`. For the full grid
  use `ingredients.compute_arrays` followed by `ingredients.select`.
- Replace the three `halomodel_P*` modules with `halomodel.pmm`,
  `halomodel.phm` and `halomodel.phh`. All take `(k, ingredients, cos, z)`,
  followed by `M_obs` for the halo spectra. The Pmm result key `state`
  is now `ingredients`. Subhalo routines moved to `halomodel.subhalo`.

## 0.1.0 — 2026-12-17

- Initial release: `cosmology`, `halo_physics`, `halo_profile`,
  `halo_statistics`, `perturbation`, `halomodel_Pmm` (halo state + P_mm,
  subhalo term included in `P_tot`), `halomodel_Phm` (P_hm), `halomodel_Phh`
  (P_hh), `subhalo`, `config`.
- Demo notebook `validation/v00_demo.ipynb` with packed Planck 2018
  measured data `validation/v00_ic0_data.npz`.
