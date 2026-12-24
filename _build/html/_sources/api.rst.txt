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

Use ``ing = hedra.ingredients.compute(cos, z)`` once per cosmology and
redshift. Pass this dictionary to all three spectra. Observed masses
are supplied separately to the two halo spectra.

To inspect the full mass grid, call ``arrays = hedra.ingredients.compute_arrays(cos, z)``
and then ``ing = hedra.ingredients.select(arrays, z)``. Selection applies the
mass window, filters invalid bins and computes the unresolved fraction.
The selected dictionary contains these fields in order.

* ``M`` holds virial mass centers in solar masses divided by h. Each row of
  ``M_bounds`` holds the lower and upper edges of the same bin, even after filtering.
* ``nu`` is the virial peak height. ``M_ein`` and ``nu_ein`` refer to the total
  Einasto mass and its peak height. ``R_vir`` is the physical virial radius.
* ``c``, ``alpha``, ``r_s`` and ``rho_s`` describe the Einasto profile.
* ``nhalo`` is physical number density integrated over each bin. ``bias``
  is the linear bias used by the matter and halo--matter spectra.
* ``f_halo`` sums ``nhalo * M_ein / cos.rho_cb(z)``. The clustering fraction
  ``F_halo`` also weights each bin by ``bias``. Their complements are
  ``f_unr`` and ``F_unr``, respectively. If ``F_halo`` exceeds unity,
  selection warns and sets ``F_unr`` to zero. The original integral
  remains visible, so the two clustering fractions then sum to more than one.
* ``cos`` references the input cosmology object and ``z`` records the redshift.
  Use the same cosmology and redshift for all spectrum calls.

The integration limits follow the simulation calibration in config.
Phm inherits these limits. Pass optional Phm controls by keyword.

Only the full grid retains ``dlnnu_ein``. Matter power uses a fitted depletion
radius internally. For both halo spectra set ``rid_factor`` to the catalog
cleaning factor (default 2). The halo--matter result includes the effective
coupling ``F_unr_eff`` for each observed bin. The scalar ``f_unr`` retains
the global mass fraction. The per-bin effective bias ``b_unr`` equals
``F_unr_eff / f_unr`` for positive mass fractions and NaN otherwise.
Closure uses output samples strictly between 0.01 and 0.1 h/Mpc by default.
If none qualify, the estimator uses the same window on ``config.K_HM``.
If both windows are empty, the call raises ValueError.

Use ``hedra.ingredients.compute_rho_tilde(ing, k)`` for Fourier profiles.

``hedra.halomodel.pmm(k, ing, cos, z)`` accepts ``k`` in :math:`h/\mathrm{Mpc}` and returns a
dictionary. Its ``P_tot`` entry is the sum of ``P_1h``, ``P_2h``, ``P_hu``,
``P_uu``, and ``P_sub``. Optional controls include the perturbation-theory
backends ``hu_backend`` and ``uu_backend``, each documented
in the function's Python docstring.

Unit halo power
---------------

``hedra.ingredients.p_hat(cos, z, k)`` evaluates the unbiased unit spectrum
before exclusion or shot noise. Supply a positive scalar or array in h/Mpc.
The result has matching shape in (Mpc/h)^3. Values outside the SPT table
are NaN. No mass grid is required.

The three spectra use the same one-loop SPT prediction and match the
power law to the SPT correlation at 8 Mpc/h (amplitude ``A_hh``).
The slope is 1.58 and the transition width is 2 Mpc/h.
Inspect ``P_hat`` in the Phh result or Pmm's ``P_2h_info`` dictionary.

Unit halo exclusion
-------------------

``ingredients.p_exc_hat(cos, z, k, R_ex)`` returns the power-law exclusion
correction before bias. Supply positive k in h/Mpc and nonnegative pair
radii in comoving Mpc/h. Output shape is (n_radius, n_k) with scalar axes
omitted. Use the same k grid as Phh because the lookup depends on max(kR).
Each radius is evaluated separately as in Phh. Pmm and Phm batch pairs
and may differ slightly in numerical integration.

.. code-block:: python

   hh = halomodel.phh(k, ing, cos, z, M_obs)
   exc = ingredients.p_exc_hat(cos, z, k, hh["R_ex"])
   Phh_2h = hh["b_sq"][:, None] * (ingredients.p_hat(cos, z, k) - exc)

Halo--matter spectrum
---------------------

``hedra.halomodel.phm(k, ing, cos, z, M_obs, ...)`` computes
:math:`P_{hm}` for observed halo bins. ``M_obs`` gives one mean halo mass per
bin in :math:`M_\odot/h`. Pass ``k=None`` to use the model grid. The result is
a dictionary whose ``Phm`` value has shape ``(n_obs, n_k)``.

Halo auto spectrum
------------------

``hedra.halomodel.phh(k, ing, cos, z, M_obs, ...)`` computes
the modeled halo auto-spectrum term for each observed halo bin. The returned
``Phh`` array has shape ``(n_obs, n_k)`` and represents the two-halo result
from this function. As shown in the README example, add the constant
self-pair shot-noise term :math:`1/\bar n` when constructing the full
auto-spectrum. The number density must use the comoving-volume convention
used by the measurement. This module checks that ``ing`` was computed for the
requested redshift. Its observed-halo bias and exclusion ingredients are
computed from ``cos``, ``z``, and ``M_obs`` because they do not use the
mass-grid ingredients in ``ing``.

For complete parameter lists and return fields, inspect the docstrings of
these functions in the installed version. The model also exposes supporting
modules listed in ``hedra.__all__``.
