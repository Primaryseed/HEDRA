Depletion catalogues
====================

Apply exclusion before selecting a mass bin. A more massive halo outside
the bin can remove a halo inside it, even across a periodic boundary.
Use virial masses in Msun/h and comoving positions, virial radii and box
size in Mpc/h. The builder applies no mass cut.

Apply resolution and quality cuts to the parent sample first.
Convert kpc/h to Mpc/h by dividing by 1000. Multiply physical radii by
``1 + z`` to obtain comoving radii. Skip this step for comoving inputs.

From a periodic box to halo spectra
------------------------------------

Continue from :doc:`quickstart` with these illustrative arrays.

.. code-block:: python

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

The first two haloes are 0.2 Mpc/h apart across the boundary. The second
removes the first and lies above the bin. The third supplies the bin mean
of 2e13 Msun/h. For multiple bins, pass one mean per nonempty bin.

The calibrated catalogue uses ``rid_factor=2.0``. If you change it, rebuild
the catalogue and pass the returned factor to both spectra. Accuracy at
other factors has not been validated. The matter spectrum uses its own
fitted depletion radius.

Host assignments
----------------

A halo is removed if a strictly more massive neighbour lies closer than
``rid_factor * (radius[i] + radius[j])`` using the minimum periodic distance.
Equal masses do not remove each other. All neighbours participate, even
those removed later. The direct host maximizes ``mass[j] / (distance**2 + eps)``
with ``eps = max((0.01 * radius.min())**2, 1e-6)``. Exact ties favour the
lowest input index. Following each chain gives the final retained host.

The tree covers the full box. Queries run in batches of 16384 by default.
Lower ``chunk_size`` to reduce temporary memory for dense samples.
