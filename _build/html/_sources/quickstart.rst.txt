Quick start
===========

These examples follow the package README and use HEDRA v0.1.0.

Units and matter field
----------------------

Wavenumber :math:`k` is in :math:`h/\mathrm{Mpc}` and power is in
:math:`(\mathrm{Mpc}/h)^3`. The HEDRA matter field consists of cold dark
matter and baryons (cb). For total matter with massive neutrinos, follow the
prescription in the README and HEDRA II for combining nonlinear cb power with
the linear neutrino spectrum.

Set up a cosmology and compute :math:`P_{mm}`
---------------------------------------------

.. code-block:: python

   import numpy as np
   from hedra import config, cosmology, halomodel_Pmm

   z = 0.5
   k = config.K_HM  # h/Mpc
   cos = cosmology.set_cosmos(
       Omegab=0.048975, Omegac=0.260718, H0=67.66, sigma8=None,
       As=2.105e-9, ns=0.9665, w=-1.0, wa=0.0, mnu=0.06, z_list=[z],
   )
   arrays = halomodel_Pmm.compute_ingredients_arrays(cos, z)
   ingredients = halomodel_Pmm.ingredients_slice(arrays, z)
   Pmm = halomodel_Pmm.halo_model_pk(k, ingredients, cos, z)["P_tot"]

The first call builds an Einasto Fourier-transform table for reuse in the
same Python process. ``P_tot`` includes the one-halo and two-halo terms,
halo--unresolved and unresolved--unresolved terms, and the subhalo term.

Compute :math:`P_{hm}` and :math:`P_{hh}`
------------------------------------------

This example selects three bins in :math:`\log_{10}(M_{\rm vir}/[M_\odot/h])`
and derives their mean masses and number densities from the model mass
function. The default halo selection follows the simulation catalogue
cleaned using :math:`R_{\rm id}=2R_{\rm vir}`.

.. code-block:: python

   from hedra import halomodel_Phm, halomodel_Phh

   bins = [(12.5, 13), (13.5, 14), (14.5, 15)]
   logM = np.log10(config.M_MID)
   in_bin = [(lo <= logM) & (logM < hi) for lo, hi in bins]
   nhalo = arrays["nhalo"]
   M_obs = [np.average(config.M_MID[b], weights=nhalo[b]) for b in in_bin]
   Phm = halomodel_Phm.halo_model_phm(k, ingredients, cos, z, M_obs)["Phm"]
   Phh_2h = halomodel_Phh.halo_model_phh(k, ingredients, cos, z, M_obs)["Phh"]

   # Add the constant halo self-pair shot-noise term.
   nbar = np.array([nhalo[b].sum() for b in in_bin]) / (1 + z)**3
   Phh = Phh_2h + 1.0 / nbar[:, None]
   print(Pmm.shape, Phm.shape, Phh.shape)

The output shapes are ``(80,)`` for :math:`P_{mm}` and ``(3, 80)`` for each
halo spectrum. Rows of the halo spectra correspond to the three mass bins.

Runnable example
----------------

The repository includes ``validation/v00_demo.ipynb``. To run it, install
Jupyter and Matplotlib in the same environment and start Jupyter from the
``validation/`` directory.
