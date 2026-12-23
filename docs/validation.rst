Examples and validation
=======================

HEDRA II reports these RMS errors against the KUN simulation suite for
:math:`w_0w_a\mathrm{CDM}` cosmologies with massive neutrinos.

.. list-table:: Reported accuracy
   :header-rows: 1

   * - Spectrum
     - Redshift
     - :math:`k` (:math:`h/\mathrm{Mpc}`)
     - RMS error
   * - Matter--matter :math:`P_{mm}`
     - :math:`0\leq z\leq3`
     - :math:`0.01`--:math:`10`
     - 2.52%
   * - Halo--matter :math:`P_{hm}`
     - :math:`0\leq z\leq3`
     - :math:`0.01\leq k<3`
     - 4.03%
   * - Halo--halo :math:`P_{hh}`
     - :math:`0\leq z\leq1`
     - :math:`0.01\leq k<3`
     - 6.71%

These values describe the validation reported in HEDRA II under the ranges
shown. The repository's ``validation/v00_demo.ipynb`` notebook compares
predictions with KUN measurements for the Planck 2018 cosmology. It covers
five redshifts for matter clustering and six halo-mass bins at :math:`z=0.5`
for halo spectra.
