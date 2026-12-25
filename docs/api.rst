API reference
=============

Use ``from hedra import cosmology, ingredients, halomodel`` throughout.
The examples continue from :doc:`quickstart`.

Cosmology
---------

``hedra.cosmology.set_cosmos(...)`` configures and returns a ``Cosmology``
instance. Supply exactly one of ``sigma8`` or ``As``. The cosmological
densities ``Omegab`` and ``Omegac`` are density parameters, ``H0`` is in
km/s/Mpc, and ``mnu`` is the summed neutrino mass in eV. ``z_list`` can be
used to pre-compute power spectra at requested redshifts.

Depletion catalogue
-------------------

``hedra.depletion_cat.build(position, mass, radius, boxsize, *, rid_factor=2.0, chunk_size=None)``
accepts positions of shape (N, 3), virial masses and radii of shape (N,),
and a cubic box side. See :doc:`catalog` for units and selection rules.
All indices refer to the input arrays. The returned dictionary contains

* ``host_catalog`` and ``removal_catalog``, the retained and removed row indices.
* ``host_of``, the final host index per row. Retained rows point to themselves.
* ``host_mask``, a Boolean mask selecting retained rows.
* ``rid_factor``, the radius multiplier for both halo spectra.

Shared halo ingredients
---------------------------------

High-level host masses are virial masses in solar masses divided by h.
The virial overdensity uses the cold matter component (``cb``).
Low-level radius and mass functions in ``halo_physics`` accept other
overdensity definitions through ``mdef``.

``ingredients.M_ein(cos, z, M)`` integrates the fitted Einasto profile
to infinity. Supply positive finite virial masses. The result has the
same units and shape, with NaN for undefined profile fits. The mass
function remains calibrated in terms of the peak height at this total mass.

.. code-block:: python

   total_mass = ingredients.M_ein(cos, z, M_obs)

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

The calibrated integration range is 11.5 to 16 in log10 virial mass.
Only the full grid retains ``dlnnu_ein``. After changing abundances or biases
in the full arrays, call ``select`` again to update both fractions.

Use ``hedra.ingredients.compute_rho_tilde(ing, k)`` for Fourier profiles.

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

Matter spectrum
---------------

``hedra.halomodel.pmm(k, ing, cos, z)`` accepts ``k`` in :math:`h/\mathrm{Mpc}` and returns a
dictionary. Its ``P_tot`` entry is the sum of ``P_1h``, ``P_2h``, ``P_hu``,
``P_uu``, and ``P_sub``. Optional controls include the perturbation-theory
backends ``hu_backend`` and ``uu_backend``, each documented
in the function's Python docstring.

The subhalo amplitude ``A_sub`` is already included in ``P_sub``.
The ``P_hu`` field includes both cross terms.

Halo--matter spectrum
---------------------

``hedra.halomodel.phm(k, ing, cos, z, M_obs, ...)`` computes
:math:`P_{hm}` for observed halo bins. ``M_obs`` gives one mean halo mass per
bin in :math:`M_\odot/h`. Pass ``k=None`` to use the model grid. The result is
a dictionary whose ``Phm`` value has shape ``(n_obs, n_k)``.

The halo--matter result includes the effective
coupling ``F_unr_eff`` for each observed bin. The scalar ``f_unr`` retains
the global mass fraction. The per-bin effective bias ``b_unr`` equals
``F_unr_eff / f_unr`` for positive mass fractions and NaN otherwise.
Closure uses output samples strictly between 0.01 and 0.1 h/Mpc by default.
If none qualify, the estimator uses the same window on ``config.K_HM``.
If both windows are empty, the call raises ValueError.

Halo auto spectrum
------------------

``hedra.halomodel.phh(k, ing, cos, z, M_obs)`` returns the two-halo spectrum
in ``Phh`` with shape ``(n_obs, n_k)``. The model evaluates ``bhh`` and
``R_ex`` at the supplied mean masses. Use the same ``rid_factor`` as for Phm.

When comparing with a spectrum that includes Poisson shot noise, use
the comoving number density of each catalogue bin. For example, for
three bins in the order used in :doc:`quickstart`,

.. code-block:: python

   nbar = np.array([1e-3, 1e-4, 1e-5])  # illustrative densities in (h/Mpc)^3
   Phh = hh["Phh"] + 1.0 / nbar[:, None]
