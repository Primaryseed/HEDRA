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
