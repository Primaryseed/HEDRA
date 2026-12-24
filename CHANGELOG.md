# Changelog

## Unreleased

- All three spectra take `(k, ingredients, cos, z)`, followed by `M_obs`
  for the halo spectra. Replace the `state=` keyword and Pmm result key
  `"state"` with `ingredients=` and `"ingredients"`.
- Rename `compute_state_arrays`, `state_slice` and `phm_state_slice` to
  `compute_ingredients_arrays`, `ingredients_slice` and `phm_ingredients_slice`.

## 0.1.0 — 2026-12-17

- Initial release: `cosmology`, `halo_physics`, `halo_profile`,
  `halo_statistics`, `perturbation`, `halomodel_Pmm` (halo state + P_mm,
  subhalo term included in `P_tot`), `halomodel_Phm` (P_hm), `halomodel_Phh`
  (P_hh), `subhalo`, `config`.
- Demo notebook `validation/v00_demo.ipynb` with packed Planck 2018
  measured data `validation/v00_ic0_data.npz`.
