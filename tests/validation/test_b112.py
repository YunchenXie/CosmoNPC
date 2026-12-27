"""Independent identities for the auto B112 estimator with identical first legs."""
import numpy as np

B112 = ("B04", "B12", "B13", "B14")


def check_b112(results, compare):
    diag, survey, full, blocked = (results[k] for k in B112)
    errors = []
    for case, arrays in zip(B112, (diag, survey, full, blocked)):
        if not np.any(arrays["Bk_raw"]) or not np.any(arrays["SN3"]):
            errors.append(f"{case} empty B112 signal or SN3")
    for name in ("Bk_raw", "B_sugi", "Shot_noise", "SN0", "SN1", "SN2", "SN3"):
        matrix = np.broadcast_to(full[name], full["Bk_raw"].shape)
        vector = np.broadcast_to(diag[name], diag["Bk_raw"].shape)
        for label, x, y in [("diagonal", vector, matrix.diagonal()),
                            ("exchange", matrix.T, matrix)]:
            errors.extend(label + " " + msg for msg in compare({name: x}, {name: y})[0])
    errors.extend("block " + msg for msg in compare(blocked, full)[0])
    return errors
