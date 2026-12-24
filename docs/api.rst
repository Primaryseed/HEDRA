API reference
=============

The following functions form the main user-facing interface demonstrated by
the package README. Arguments and returned values are summarized from the
implementation in HEDRA v0.1.0.

Cosmology
---------

``hedra.cosmology.set_cosmos(...)`` configures and returns a ``Cosmology``
instance. Supply exactly one of ``sigma8`` or ``As``. The cosmological
densities ``Omegab`` and ``Omegac`` are density parameters, ``H0`` is in
km/s/Mpc, and ``mnu`` is the summed neutrino mass in eV. ``z_list`` can be
used to pre-compute power spectra at requested redshifts.

Halo ingredients and matter power
---------------------------------

``hedra.halomodel_Pmm.compute_ingredients_arrays(cos, z)`` computes the halo
arrays used by the matter model. The result is passed to
``hedra.halomodel_Pmm.ingredients_slice(arrays, z)`` to obtain the ingredients for the
requested redshift. The README's worked example then calls
``hedra.halomodel_Pmm.halo_model_pk(k, ingredients, cos, z)``. All three power
spectrum entry points accept the same dictionary. It contains model-halo
ingredients computed for one cosmology and redshift. ``M_obs`` remains a
per-call input to the halo spectra.

``halo_model_pk`` accepts ``k`` in :math:`h/\mathrm{Mpc}` and returns a
dictionary. Its ``P_tot`` entry is the sum of ``P_1h``, ``P_2h``, ``P_hu``,
``P_uu``, and ``P_sub``. Optional controls include the perturbation-theory
backends ``hh_backend``, ``hu_backend``, and ``uu_backend``, each documented
in the function's Python docstring.

Halo--matter spectrum
---------------------

``hedra.halomodel_Phm.halo_model_phm(k, ingredients, cos, z, M_obs, ...)`` computes
:math:`P_{hm}` for observed halo bins. ``M_obs`` gives one mean halo mass per
bin in :math:`M_\odot/h`. Pass ``k=None`` to use the model grid. The result is
a dictionary whose ``Phm`` value has shape ``(n_obs, n_k)``.

Halo auto spectrum
------------------

``hedra.halomodel_Phh.halo_model_phh(k, ingredients, cos, z, M_obs, ...)`` computes
the modeled halo auto-spectrum term for each observed halo bin. The returned
``Phh`` array has shape ``(n_obs, n_k)`` and represents the two-halo result
from this function. As shown in the README example, add the constant
self-pair shot-noise term :math:`1/\bar n` when constructing the full
auto-spectrum. The number density must use the comoving-volume convention
used by the measurement. This module checks that ``ingredients`` were computed for the
requested redshift. Its observed-halo bias and exclusion ingredients are
computed from ``cos``, ``z``, and ``M_obs`` because they do not use the
mass-grid ingredients in ``ingredients``.

For complete parameter lists and return fields, inspect the docstrings of
these functions in the installed version. The model also exposes supporting
modules listed in ``hedra.__all__``.
