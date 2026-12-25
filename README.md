# HEDRA

**H**alo mod**E**l based on the **D**epletion **RA**dius · [Development branch](https://github.com/Primaryseed/HEDRA/tree/feature/depletion-catalog)

> The examples below use the development branch. The default branch still provides the earlier API.

HEDRA is a physical halo model for predicting the nonlinear clustering of
matter and dark matter haloes across redshifts and cosmologies.

[HEDRA I](https://arxiv.org/abs/2612.31921) calibrates the halo mass function,
halo bias and reduced halo–halo correlation function used in HEDRA II.
It uses the depletion radius $R_{\rm id}$ as the halo boundary for exclusion
and reassigns halo masses using extended Einasto profiles, accounting for
the cosmology dependence of their concentration and shape parameters.

[HEDRA II](https://arxiv.org/abs/2612.31932) combines these halo ingredients
with contributions from unresolved matter and substructure to accurately
predict three power spectra across redshifts and cosmologies:

- Matter power spectrum $P_{\rm mm}(k)$
- Halo–matter cross spectrum $P_{\rm hm}(k \mid m)$
- Halo auto spectrum $P_{\rm hh}(k \mid m,m)$

![HEDRA predictions and KUN measurements for all three power spectra, with model-to-simulation ratios below](validation/hedra-spectra.png)

*HEDRA (lines) and selected KUN measurements (circles) for the Planck 2018
cosmology. The left panel shows matter clustering at $z=0, 1, 3$. The other
two panels show the same three mass bins at $z=0.5$, with matching colours
for 12.5–13, 13.5–14 and 14.5–15 in $\log_{10}(M_{\rm vir}/[M_\odot/h])$.
The shaded regions mark where HEDRA/KUN is within ±5% of unity.*

## Installation

HEDRA requires **Python 3.11 or later**.

Install the version used in this guide.

```bash
git clone --branch feature/depletion-catalog https://github.com/Primaryseed/HEDRA.git
cd HEDRA
python -m pip install .
```

This installs HEDRA and its dependencies (NumPy, SciPy, CAMB, hankl and FAST-PT).
For development, use `python -m pip install -e .` instead of the last command.

## Quick start

Compute the halo ingredients once for a given cosmology and redshift.
For the halo spectra, supply one mean virial mass per bin in $M_\odot/h$.

```python
import numpy as np
from hedra import config, cosmology, ingredients, halomodel

z = 0.5
k = config.K_HM  # h/Mpc
cos = cosmology.set_cosmos(
    Omegab=0.048975, Omegac=0.260718, H0=67.66, sigma8=None,
    As=2.105e-9, ns=0.9665, w=-1.0, wa=0.0, mnu=0.06, z_list=[z],
)

M_obs = np.array([1e13, 1e14, 5e14])  # Msun/h
ing = ingredients.compute(cos, z)

Pmm = halomodel.pmm(k, ing, cos, z)["P_tot"]
Phm = halomodel.phm(k, ing, cos, z, M_obs)["Phm"]
hh = halomodel.phh(k, ing, cos, z, M_obs)
Phh_2h = hh["Phh"]
```

`Pmm` contains 80 samples of the cold matter (CDM + baryons) power spectrum.
`Phm` and `Phh_2h` each have shape `(3, 80)`, with one row per mass.
`Phh_2h` gives the two-halo contribution. All spectra use comoving
$k$ in $h/\mathrm{Mpc}$ and power in $(\mathrm{Mpc}/h)^3$.

### Reconstruct the halo auto spectrum

Use the exclusion radii and bias from the same halo sample to recover
`Phh_2h` from the unit halo power and its exclusion correction.

```python
P_hat = ingredients.p_hat(cos, z, k)
P_exc_hat = ingredients.p_exc_hat(cos, z, k, hh["R_ex"])
Phh_2h = hh["b_sq"][:, None] * (P_hat - P_exc_hat)
```

See the [API reference](https://github.com/Primaryseed/HEDRA/blob/feature/depletion-catalog/docs/api.rst) for returned fields and the
[model guide](https://github.com/Primaryseed/HEDRA/blob/feature/depletion-catalog/docs/model.rst) for mass definitions and catalogue selection.

### Build a depletion catalogue

Apply exclusion before selecting a mass bin. A more massive halo outside
the bin can remove a halo inside it, even across a periodic boundary.
Use virial masses in Msun/h and comoving positions, virial radii and box
size in Mpc/h. The builder applies no mass cut.

This example continues from the quick start.

```python
from hedra import depletion_cat

position = np.array([[0.1, 5, 5], [99.9, 5, 5], [40, 5, 5]])
mass = np.array([1e13, 2e14, 2e13])
radius = np.array([0.45, 1.2, 0.56])
cat = depletion_cat.build(position, mass, radius, boxsize=100.0)

selected = cat["host_mask"] & (mass >= 1e13) & (mass < 1e14)
M_obs = np.array([mass[selected].mean()])
factor = cat["rid_factor"]
Phm = halomodel.phm(k, ing, cos, z, M_obs, rid_factor=factor)["Phm"]
Phh_2h = halomodel.phh(k, ing, cos, z, M_obs, rid_factor=factor)["Phh"]
```

Only the third halo remains in this bin. Pass the same `rid_factor`
(default 2) to both halo spectra. See the [catalogue guide](https://github.com/Primaryseed/HEDRA/blob/feature/depletion-catalog/docs/catalog.rst)
for units, host assignments and memory usage.

## Examples and validation

The [demo notebook](https://github.com/Primaryseed/HEDRA/blob/feature/depletion-catalog/validation/v00_demo.ipynb) compares HEDRA with
[measurements from KUN](https://github.com/Primaryseed/HEDRA/blob/feature/depletion-catalog/validation/v00_ic0_data.npz) for the Planck 2018
cosmology. It covers five redshifts for matter clustering and six halo
mass bins at $z=0.5$ for the halo spectra. To run it, install Jupyter and
Matplotlib in the same environment and start Jupyter from `validation/`.

Across the KUN simulation suite, HEDRA II reports the following results
for $w_0w_a\mathrm{CDM}$ cosmologies with massive neutrinos.

| Spectrum | Redshift | $k$ in $h/\mathrm{Mpc}$ | RMS error |
| --- | --- | --- | --- |
| Matter–matter $P_{\rm mm}$ | $0 \leq z \leq 3$ | $0.01$–$10$ | 2.52% |
| Halo–matter $P_{\rm hm}$ | $0 \leq z \leq 3$ | $0.01 \leq k < 3$ | 4.03% |
| Halo–halo $P_{\rm hh}$ | $0 \leq z \leq 1$ | $0.01 \leq k < 3$ | 6.71% |

<details>
<summary>Reproducing independent redshift snapshots</summary>

CAMB can extend its power spectrum table as calls request larger
wavenumbers. To follow the notebook's initialization for each snapshot,
call `hedra.perturbation.clear_caches()` and create a fresh cosmology with
`z_list=[z]` before computing the spectra.

</details>

## Citation

If you use HEDRA in your research, please cite both papers.

- Y. Zhou, J. Han, Z. Chen, L. Gao, S. Gavas, Y. Jing, W. Wang, X. Yang & Y. Yu (2026),
  **HEDRA I**: Universal descriptions for ingredients of the Halo modEl based on the Depletion RAdius —
  [arXiv:2612.31921](https://arxiv.org/abs/2612.31921)
- Y. Zhou, J. Han, Z. Chen, L. Gao, S. Gavas, Y. Jing, X. Yang & Y. Yu (2026),
  **HEDRA II**: accurate predictions of halo and matter clustering across redshifts and cosmologies based on a physical halo model —
  [arXiv:2612.31932](https://arxiv.org/abs/2612.31932)

## Related work

The model is based on the depletion-radius framework for dark matter haloes:

- Y. Zhou & J. Han (2023), "A physical and concise halo model based on the
  depletion radius", MNRAS 525, 2489 —
  [doi:10.1093/mnras/stad2375](https://doi.org/10.1093/mnras/stad2375),
  [arXiv:2303.10886](https://arxiv.org/abs/2303.10886)
- Y. Zhou & J. Han (2025), "Einasto Profile as the Halo Model Solution
  Coupled to the Depletion Radius", ApJ 979, 55 —
  [doi:10.3847/1538-4357/ad9de8](https://doi.org/10.3847/1538-4357/ad9de8),
  [arXiv:2407.08381](https://arxiv.org/abs/2407.08381)
- M. Fong & J. Han (2021), "A natural boundary of dark matter haloes
  revealed around the minimum bias and maximum infall locations",
  MNRAS 503, 4250 —
  [doi:10.1093/mnras/stab259](https://doi.org/10.1093/mnras/stab259),
  [arXiv:2008.03477](https://arxiv.org/abs/2008.03477)
- Z.-Z. Li & J. Han (2021), "The Outermost Edges of the Milky Way Halo
  from Galaxy Kinematics", ApJL 915, L18 —
  [doi:10.3847/2041-8213/ac0a7f](https://doi.org/10.3847/2041-8213/ac0a7f),
  [arXiv:2105.04978](https://arxiv.org/abs/2105.04978)
- M. Fong et al. (2022), "First measurement of the characteristic depletion
  radius of dark matter haloes from weak lensing", MNRAS 513, 4754 —
  [doi:10.1093/mnras/stac1263](https://doi.org/10.1093/mnras/stac1263),
  [arXiv:2205.01816](https://arxiv.org/abs/2205.01816)
- H. Gao, J. Han, M. Fong, Y. P. Jing & Z. Li (2023), "Physical Evolution
  of Dark Matter Halo around the Depletion Boundary", ApJ 953, 37 —
  [doi:10.3847/1538-4357/acdfcd](https://doi.org/10.3847/1538-4357/acdfcd),
  [arXiv:2303.10887](https://arxiv.org/abs/2303.10887)
- Y. Zhou & J. Han (2026), "Accretion history dependence of the halo
  depletion radius" —
  [arXiv:2603.00421](https://arxiv.org/abs/2603.00421)

## Contact

Please use [GitHub Issues](https://github.com/Primaryseed/HEDRA/issues)
for questions, bug reports and suggestions.
