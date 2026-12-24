"""Run from a checkout with PYTHONPATH=src. Write a reference or compare it."""
import argparse
from pathlib import Path

import numpy as np
from hedra import config, cosmology, perturbation
from hedra import halomodel_Pmm as ingredients
from hedra.halomodel_Pmm import halo_model_pk as pmm
from hedra.halomodel_Phm import halo_model_phm as phm
from hedra.halomodel_Phh import halo_model_phh as phh


def predictions():
    data = np.load(Path(__file__).with_name("v00_ic0_data.npz"))
    out = {}

    def collect(prefix, result):
        for name, value in result.items():
            key = f"{prefix}/{name}"
            if isinstance(value, dict):
                collect(key, value)
            elif name != "elapsed_s" and not isinstance(value, str):
                out[key] = np.array(value, copy=True)

    def setup(z):
        perturbation.clear_caches()
        cos = cosmology.set_cosmos(Omegab=.048975, Omegac=.260718, H0=67.66,
                                   sigma8=None, As=2.105e-9, ns=.9665, w=-1.,
                                   wa=0., mnu=.06, z_list=[z])
        arrays = ingredients.compute_ingredients_arrays(cos, z)
        collect(f"{z}/arrays", arrays)
        return cos, ingredients.ingredients_slice(arrays, z)

    snaps = [float(config.Z_LIST[i]) for i in config.ISNAP_ARR]
    for z in snaps:
        cos, ing = setup(z)
        collect(f"{z}/mm", pmm(config.K_HM, ing, cos, z))
    z = 0.5
    cos, ing = setup(z)
    masses = data["Mvir_mean"][snaps.index(z)]
    collect("hm", phm(data["k_hm"], ing, cos, z, masses))
    collect("hh", phh(data["k_hm"], ing, cos, z, masses))
    for key in ("hm/Phm", "hh/Phh", *(f"{z}/mm/P_tot" for z in snaps)):
        assert np.isfinite(out[key]).all(), key
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results = predictions()
    if args.write:
        with args.reference.open("xb") as stream:
            np.savez_compressed(stream, **results)
    else:
        with np.load(args.reference) as reference:
            assert set(reference.files) == set(results)
            for key, value in results.items():
                np.testing.assert_array_equal(value, reference[key], err_msg=key)
    print(len(results), "numeric fields", "saved" if args.write else "matched")
