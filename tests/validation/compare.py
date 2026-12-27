"""Only the local, just-produced run_stats output uses NumPy pickle."""
import numpy as np


def extract(folder, cfg):
    path, = folder.glob("*.npy")
    result = np.load(path, allow_pickle=True).item()
    pk = cfg["statistic"] == "pk"
    fields = ["P0", "P2", "P4", "k_num"] if pk else [
        "B_sugi", "Bk_raw", "Shot_noise", "nmodes", "I_norm"]
    fields.append("k_eff")
    if cfg["geometry"] == "survey-like":
        fields.extend(["I_norm", "alpha_a", "boxcenter"])
        if pk:
            fields.append("N0")
    elif pk:
        fields.append("P_shot")
    arrays = {k: np.asarray(result[k]) for k in fields}
    for k, v in result.items():
        if k.startswith(("N_gal_", "NZ_", "I_", "S_LM_")) or k == "alpha_b":
            if v is not None:
                arrays[k] = np.asarray(v)
    for tag, bounds in result.get("catalog_bounds", {}).items():
        arrays["count." + tag] = np.asarray(bounds["N_objects"])
    if not pk:
        for k in ["SN0", "SN1", "SN2", "SN3"]:
            arrays[k] = np.asarray(result["SN_terms"][k])
    return arrays


def compare(actual, reference):
    errors = []
    worst = 0.
    for key in sorted(actual.keys() | reference.keys()):
        if key not in actual or key not in reference:
            errors.append(f"{key} missing from {'result' if key not in actual else 'reference'}")
            continue
        x, y = actual[key], reference[key]
        if x.shape != y.shape or not x.size:
            errors.append(f"{key} shape {x.shape} vs {y.shape}")
            continue
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            errors.append(f"{key} nonfinite")
            continue
        scale = float(np.max(np.abs(y)))
        if key.startswith(("count.", "N_gal_", "nmodes", "k_num")):
            tol = np.zeros_like(y, dtype=float)
        elif key.startswith(("B", "Shot_noise", "SN")):
            tol = 1e-8 * np.abs(y) + 1e-10 * scale
        elif key in ("P0", "P2", "P4"):
            tol = 1e-9 * np.abs(y) + 1e-11 * scale
        elif key == "k_eff":
            tol = 1e-12 * np.abs(y) + 1e-14
        else:
            tol = 1e-11 * np.abs(y) + 1e-13 * scale
        delta = np.abs(x - y)
        worst = max(worst, float(delta.max()) / (scale or 1.))
        if np.any(delta > tol):
            idx = tuple(map(int, np.unravel_index(np.argmax(delta - tol), x.shape)))
            errors.append(f"{key}{idx} expected {y[idx]}, got {x[idx]}, "
                          f"abs_diff={delta[idx]:.6g}, tolerance={tol[idx]:.6g}")
    return errors, worst


def check_output(arrays, cfg):
    errors, _ = compare(arrays, arrays)
    n = cfg["k_bins"]
    pk = cfg["statistic"] == "pk"
    count = arrays["k_num" if pk else "nmodes"]
    if count.shape != (n,) or np.any(count <= 0):
        errors.append("invalid mode counts")
    edges = np.linspace(cfg["k_min"], cfg["k_max"], n+1)
    k = arrays["k_eff"]
    if k.shape != (n,) or np.any(k < edges[:-1]) or np.any(k > edges[1:]):
        errors.append("invalid effective wavenumbers")
    shape = (n, n) if cfg.get("data_vector_mode") == "full" else (n,)
    for name in (["P0", "P2", "P4"] if pk else ["Bk_raw", "B_sugi", "Shot_noise"]):
        if arrays[name].shape != shape:
            errors.append(f"{name} expected {shape}")
    if not pk:
        derived = {"Shot_noise": sum(arrays[f"SN{i}"] for i in range(4)),
                   "B_sugi": arrays["Bk_raw"] - arrays["Shot_noise"]}
        errors.extend(compare(derived, {k: arrays[k] for k in derived})[0])
    return errors
