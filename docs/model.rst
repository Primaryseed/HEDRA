Model structure
===============

Depletion-radius halo population
--------------------------------

The depletion radius :math:`R_{\rm id}` is the radius at which the mass
inflow rate reaches its maximum. HEDRA's halo ingredients are calibrated for
this boundary. In the simulation analysis described in HEDRA I, a
depletion-radius catalogue is constructed from the original ROCKSTAR host
catalogue using a hard-sphere exclusion criterion. For each pair of halos
with overlapping depletion regions, the more massive halo is retained and
the less massive halo is removed.

The resulting catalogue has halo demographics distinct from those of the
original ROCKSTAR catalogue. Halo mass assignment and matching profiles are
treated consistently with the adopted boundary. HEDRA I describes the
treatment of exclusion and mass reassignment, and calibrates relations for
the Einasto profile parameters.

Power-spectrum predictions
--------------------------

HEDRA combines three contributions.

* The **halo component** uses calibrated halo abundance, bias, profiles, and
  clustering based on the depletion-radius halo population.
* The **unresolved component** describes matter outside the halo component
  using linear theory and one-loop perturbation theory. It is increasingly
  important at high redshift.
* The **subhalo component** accounts for small-scale substructure and
  primarily contributes at :math:`k>1\,h\,\mathrm{Mpc}^{-1}` in the
  analyses reported in HEDRA II.

Together these ingredients provide predictions for :math:`P_{mm}`,
:math:`P_{hm}`, and :math:`P_{hh}`. Detailed equations and fitting
prescriptions are given in HEDRA I and HEDRA II.

Mass and radius conventions
---------------------------

HEDRA predicts cold matter (CDM and baryons) clustering. For a total
matter estimate under the assumption of fully correlated fields, combine
the square roots of the nonlinear cold matter and linear neutrino spectra
with their respective mass fractions, then square the sum.

The mass grid and observed bins use virial mass. The mass and clustering
fractions use the integrated Einasto mass. Matter power uses a fitted
depletion radius. For the halo spectra, ``rid_factor`` follows the catalogue
cleaning prescription. The comoving radius is
:math:`R_{\rm id}=(1+z)\,\mathrm{rid\_factor}\,R_{\rm vir}`
for physical virial radius :math:`R_{\rm vir}`. Pair exclusion uses the
sum of the two comoving radii.

Substructure in matter power
----------------------------

For the subhalo mass function, HEDRA converts each host virial mass to
:math:`M_{200c}` using its Einasto profile. Subhaloes also use
:math:`M_{200c}`, with profiles truncated at :math:`R_{200c}`.
The mass integral runs from :math:`10^{10}\,M_\odot/h` to the host mass.
For small subhalo mass fractions HEDRA approximates the effect of
substructure by adding ``P_sub`` to matter power. The host mass already
includes its subhaloes, so they contribute only once to the mass budget.

A warning about skipped bins or nonfinite profiles means that ``P_sub``
may be incomplete. An invalid amplitude raises a warning and the model
retains the fitted value.
