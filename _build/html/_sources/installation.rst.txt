Installation
============

Requirements
------------

HEDRA requires Python 3.11 or later. Installing the package also installs
NumPy, SciPy, CAMB, hankl, and FAST-PT.

Install the development branch
----------------------------------

.. code-block:: console

   git clone --branch refactor/a7-subhalo-profile https://github.com/Primaryseed/HEDRA.git
   cd HEDRA
   python -m pip install .

For an editable development installation, use:

.. code-block:: console

   python -m pip install -e .

The package is imported as ``hedra``.
