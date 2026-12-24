Quick start
===========

Compute three spectra
---------------------

Set the cosmology and redshift once. The halo spectra take the mean
virial mass of each observed bin in :math:`M_\odot/h`. Replace the three
example masses below with your catalogue values.

.. code-block:: python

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

The first call builds a reusable Einasto Fourier table. The default grid
has 80 comoving wavenumbers in :math:`h/\mathrm{Mpc}`. Power is in
:math:`(\mathrm{Mpc}/h)^3`.

* ``Pmm`` has shape ``(80,)`` and includes substructure.
* ``Phm`` and ``Phh_2h`` have shape ``(3, 80)``. Rows follow the order of
  ``M_obs``. The halo auto result is the two-halo contribution.

For a different catalogue cleaning factor, pass the same ``rid_factor``
to both halo spectra. The default is 2.

Inspect the ingredients
-----------------------

.. code-block:: python

   print(ing["f_halo"], ing["F_halo"])
   P_hat = ingredients.p_hat(cos, z, k)
   P_exc_hat = ingredients.p_exc_hat(cos, z, k, hh["R_ex"])
   np.testing.assert_allclose(Phh_2h, hh["b_sq"][:, None] * (P_hat - P_exc_hat))

The first two numbers are the resolved mass fraction and the bias-weighted
clustering fraction. See :doc:`api` for individual components and
:doc:`validation` for a comparison with simulated spectra.
