"""Frozen validation inputs, independent of the example configurations."""
import hashlib

import fitsio
import h5py
import numpy as np

BOX = "molino.z0.0.fiducial.nbody1.hod0.hdf5"
DATA = "galaxy_DR12v5_LOWZ_South.fits"
RAND = "random0_DR12v5_LOWZ_South.fits"
COLUMNS = ["RA", "DEC", "Z", "WEIGHT_FKP", "NZ",
           "WEIGHT_SYSTOT", "WEIGHT_NOZ", "WEIGHT_CP"]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(root, cache, *, split=True):
    """Partition every row exactly once, independently of MPI size."""
    cache.mkdir(parents=True, exist_ok=True)
    with h5py.File(root / BOX) as f:
        pos, vel = f["pos"][:], f["vel"][:]
    groups = {"": slice(None)}
    if split:
        mask = np.arange(len(pos)) % 5 < 3
        groups.update(a=mask, b=~mask)
    for tag, rows in groups.items():
        with h5py.File(cache / f"box{tag}.h5", "w") as out:
            for i, axis in enumerate("XYZ"):
                out[axis] = pos[rows, i]
                out["V" + axis] = vel[rows, i]
    if not split:
        return
    for name, prefix in [(DATA, "data"), (RAND, "rand")]:
        with fitsio.FITS(str(root / name)) as f:
            table = f[1]
            cols = COLUMNS if name == DATA else COLUMNS[:5]
            for start in range(0, table.get_nrows(), 200000):
                block = table[cols][start:start + 200000]
                mask = (np.arange(len(block)) + start) % 5 < 3
                for tag, selection in [("a", mask), ("b", ~mask)]:
                    path = str(cache / f"{prefix}{tag}.fits")
                    if start == 0:
                        fitsio.write(path, block[selection], clobber=True)
                    else:
                        with fitsio.FITS(path, "rw") as out:
                            out[1].append(block[selection])


def cases(root, cache):
    result = {}

    def add(key, survey, tracer, angular=None, mode="diagonal", shot="fft",
            block="full"):
        cross = "b" in tracer
        catalogs = {}
        for tag in "abc":
            part = tag if cross else ""
            data = cache / f"box{part}.h5"
            rand = None
            if tag == "c" or (not cross and tag == "b"):
                data = None
            elif survey:
                data = cache / f"data{part}.fits" if cross else root / DATA
                rand = cache / f"rand{part}.fits" if cross else root / RAND
            catalogs["data_" + tag] = str(data) if data else None
            catalogs["randoms_" + tag] = str(rand) if rand else None
        cfg = dict(statistic="bk_sugi" if angular else "pk",
                   geometry="survey-like" if survey else "box-like",
                   correlation_mode="cross" if cross else "auto", catalogs=catalogs,
                   nmesh=[64]*3, boxsize=[1800. if survey else 1000.]*3,
                   sampler="tsc", interlaced=not (angular or cross),
                   normalization_scheme="mesh" if angular or cross else "particle",
                   k_min=0. if key == "P01" else .01,
                   k_max=.09 if not survey else .05, k_bins=4)
        if survey:
            if cross and angular:
                cfg["normalization_scheme"] = "mixed-mesh"
            cfg.update(column_names=COLUMNS, z_range=[.15, .43],
                       comp_weight_plan=dict(scheme="boss", name_alias=None),
                       alpha_scheme="nbodykit",
                       cosmology=dict(h=.676, Omega0=.31, Omega0_b=.048,
                                      Omega0_cdm=.259115, n_s=.96, sigma8=.8288))
        else:
            cfg.update(column_names="X Y Z VX VY VZ".split(), rsd=[0, 0, 1],
                       redshift_box=0., apply_rsd=True, cosmology=dict(h=.6711, Omega0=.3175))
        if angular:
            cfg.update(angu_config=list(map(int, angular)), tracer_type=tracer,
                       data_vector_mode=mode, shotnoise_mode=shot, block_size=block)
        else:
            cfg.update(poles=[0, 2, 4])
        result[key] = cfg

    add("P01", False, "aa")
    add("P02", False, "ab")
    add("P03", True, "aa")
    add("P04", True, "ab")
    add("B01", False, "aaa", "000", "full")
    add("B02", False, "aaa", "202", "full", "ana")
    add("B03", False, "aaa", "220", shot="fsr")
    add("B04", False, "aaa", "112")
    add("B05", False, "aab", "202", "full", "sugi")
    add("B06", False, "abb", "202")
    add("B07", True, "aaa", "000", "full", "ana")
    add("B08", True, "aaa", "202")
    add("B09", True, "aaa", "220", shot="sugi")
    add("B10", True, "aab", "202", "full", "fsr")
    add("B11", True, "abb", "202", shot="ana")
    add("B12", True, "aaa", "112")
    add("B13", False, "aaa", "112", "full")
    add("B14", False, "aaa", "112", "full", block=2)
    return result
