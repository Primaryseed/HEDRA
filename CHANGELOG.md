# Changelog

## Unreleased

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
