# HEDRA

**H**alo mod**E**l based on the **D**epletion **RA**dius · [v0.1.0](CHANGELOG.md)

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

```bash
git clone https://github.com/Primaryseed/HEDRA.git
cd HEDRA
python -m pip install .
```

This installs HEDRA and its dependencies (NumPy, SciPy, CAMB, hankl and FAST-PT).
For development, use `python -m pip install -e .` instead of the last command.

## Quick start

Run the examples in order. All three spectra use comoving wavenumbers in
$h/\mathrm{Mpc}$ and return power in $(\mathrm{Mpc}/h)^3$.
The matter field in HEDRA comprises cold dark matter and baryons (cb).
To estimate the total matter power spectrum, combine HEDRA’s nonlinear
cb spectrum with the linear massive neutrino spectrum from CAMB. Assuming
the two fields are fully correlated, weight the square roots of the spectra
by their respective matter fractions and square the sum.

### Matter power spectrum

```python
import numpy as np
from hedra import config, cosmology, ingredients, halomodel

z = 0.5
k = config.K_HM  # h/Mpc
cos = cosmology.set_cosmos(
    Omegab=0.048975, Omegac=0.260718, H0=67.66, sigma8=None,
    As=2.105e-9, ns=0.9665, w=-1.0, wa=0.0, mnu=0.06, z_list=[z],
)

ing = ingredients.compute(cos, z)
Pmm = halomodel.pmm(k, ing, cos, z)["P_tot"]
```

The first call builds an Einasto Fourier transform table for reuse in the
same Python process. The full model spectrum $P_{\rm tot}$ includes the one-halo and
two-halo terms, the halo–unresolved and unresolved–unresolved terms,
and the subhalo contribution.

### Unit halo power

With the same cosmology and redshift, evaluate the unit spectrum before
halo bias, exclusion and shot noise. This call also works without building
the mass grid.

```python
P_hat = ingredients.p_hat(cos, z, k)
```

### Halo–matter cross spectrum

Supply one mean virial mass per halo bin. The default halo selection follows
the simulation catalogue cleaned using $R_{\rm id}=2R_{\rm vir}$.

```python
# Use the three log10(Mvir / [Msun/h]) bins shown above.
bins = [(12.5, 13), (13.5, 14), (14.5, 15)]
logM = np.log10(ing["M"])
in_bin = [(lo <= logM) & (logM < hi) for lo, hi in bins]
nhalo = ing["nhalo"]  # physical number density per fine mass bin
M_obs = [np.average(ing["M"][b], weights=nhalo[b]) for b in in_bin]
Phm = halomodel.phm(k, ing, cos, z, M_obs)["Phm"]
```

### Halo auto spectrum

```python
Phh_2h = halomodel.phh(k, ing, cos, z, M_obs)["Phh"]

# Only the halo auto spectrum has a one-halo term from halo self-pairs.
# This shot noise is constant in k. Use the comoving density of each bin.
nbar = np.array([nhalo[b].sum() for b in in_bin]) / (1 + z)**3
Phh_1h = 1.0 / nbar[:, None]
Phh = Phh_1h + Phh_2h
print(Pmm.shape, Phm.shape, Phh.shape)
```

This prints `(80,) (3, 80) (3, 80)`. Each row of $P_{\rm hm}$ and $P_{\rm hh}$ corresponds
to one mass bin. This example computes both mean masses and number densities
from the model mass function.

## Examples and validation

The [demo notebook](validation/v00_demo.ipynb) compares HEDRA with
[measurements from KUN](validation/v00_ic0_data.npz) for the Planck 2018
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
