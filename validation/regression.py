"""Run from a checkout with PYTHONPATH=src. Write a reference or compare it."""
import argparse
from pathlib import Path

import numpy as np
from hedra import config, cosmology, perturbation
from hedra import ingredients
from hedra.halomodel import pmm, phm, phh


def predictions():
    data = np.load(Path(__file__).with_name("v00_ic0_data.npz"))
    out = {}

    def collect(prefix, result):
        for name, value in result.items():
            key = f"{prefix}/{name}"
            if name == "cos":
                continue
            if isinstance(value, dict):
                collect(key, value)
            elif name != "elapsed_s" and not isinstance(value, str):
                out[key] = np.array(value, copy=True)

    def setup(z):
        perturbation.clear_caches()
        cos = cosmology.set_cosmos(Omegab=.048975, Omegac=.260718, H0=67.66,
                                   sigma8=None, As=2.105e-9, ns=.9665, w=-1.,
                                   wa=0., mnu=.06, z_list=[z])
        arrays = ingredients.compute_arrays(cos, z)
        collect(f"{z}/arrays", arrays)
        ing = ingredients.select(arrays, z)
        assert ing["cos"] is cos and ing["z"] == z
        assert len(ing) == 18 and list(ing)[-2:] == ["cos", "z"]
        idx = np.searchsorted(config.M_MID, ing["M"])
        np.testing.assert_array_equal(ing["M_bounds"][:, 0], config.M_BINS[idx])
        np.testing.assert_array_equal(ing["M_bounds"][:, 1], config.M_BINS[idx + 1])
        np.testing.assert_array_equal(ing["nu"], arrays["nu"][idx])
        weights = ing["nhalo"] * ing["M_ein"] / cos.rho_cb(z)
        for prefix, expected in (("f", weights.sum()), ("F", weights @ ing["bias"])):
            np.testing.assert_allclose(ing[prefix + "_halo"], expected, rtol=1e-12)
            np.testing.assert_allclose(ing[prefix + "_unr"], (max(0, 1 - expected) if prefix == "F" else 1 - expected), atol=1e-14)
        np.testing.assert_allclose(ingredients.M_ein(cos, z, ing["M"]),
                                   ing["M_ein"], rtol=1e-12)
        single = ingredients.M_ein(cos, z, ing["M"][0])
        assert isinstance(single, float)
        np.testing.assert_allclose(single, ing["M_ein"][0], rtol=1e-12)
        return cos, ing

    snaps = [float(config.Z_LIST[i]) for i in config.ISNAP_ARR]
    for z in snaps:
        cos, ing = setup(z)
        mm = pmm(config.K_HM, ing, cos, z)
        collect(f"{z}/mm", mm)
        unit = ingredients.p_hat(cos, z, config.K_HM)
        assert np.isfinite(unit).all()
        np.testing.assert_array_equal(unit, mm["P_2h_info"]["P_hat"])
        np.testing.assert_allclose(ingredients.p_hat(cos, z, config.K_HM[5]), unit[5])
    z = 0.5
    cos, ing = setup(z)
    masses = data["Mvir_mean"][snaps.index(z)]
    collect("hm", phm(data["k_hm"], ing, cos, z, masses))
    hh = phh(data["k_hm"], ing, cos, z, masses)
    collect("hh", hh)
    k = data["k_hm"]
    radii = hh["R_ex"]
    exc = ingredients.p_exc_hat(cos, z, k, radii)
    np.testing.assert_array_equal(exc[0], ingredients.p_exc_hat(cos, z, k, radii[0]))
    np.testing.assert_array_equal(hh["Phh"], hh["b_sq"][:, None] *
                                  (ingredients.p_hat(cos, z, k) - exc))
    assert ingredients.p_exc_hat(cos, z, 0.1, 0.) == 0.
    np.testing.assert_array_equal(ingredients.p_hat(cos, z, data["k_hm"]), hh["P_hat"])
    # Extra grids may extend the CAMB table. Isolate them from baseline predictions.
    cos, ing = setup(z)
    high = phm(np.geomspace(1., 10., 50), ing, cos, z, masses)
    default = phm(None, ing, cos, z, masses)
    np.testing.assert_allclose(high["F_unr_eff"], default["F_unr_eff"], rtol=1e-12)
    assert high["Phm"].shape == (len(masses), 50)
    assert high["f_unr"] == ing["f_unr"]
    np.testing.assert_allclose(high["b_unr"] * high["f_unr"], high["F_unr_eff"])
    assert np.all(high["F_unr_eff"] >= 0)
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
