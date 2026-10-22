"""Accuracy of a reference method against HEOM.

The metric follows the Padé-order scan: for each observable the relative
``L2`` error over the calculation window, averaged over the five observables
(``P0``, the two coherences, the autocorrelation and the cross-correlation)::

    E_i   = || y_i - y_i^HEOM ||_2 / || y_i^HEOM ||_2
    MRE   = (1/5) sum_i E_i

``mre`` returns the fraction; multiply by 100 for the percentage used in the
Padé scan tables.
"""
import numpy as np

from fsutils import load_npz, load_group, load_config
from pltools import parse_xlims

# (quantity, component): the five observables of the comparison
OBSERVABLES = (("pop", 0), ("cohe", None), ("cohem", None),
               ("corr", None), ("xorr", None))


def _load(prefix: str, method: str, case: str, quantity: str,
          tag: str = None):
    """``(t, y)`` of one observable for one ``(method, case)``."""
    d = "./output/data/" + prefix + "/"
    if method == "mkct":
        # The MKCT archives are grouped by quantity: one (t, y) per case,
        # with the coherence carrying both branches, (+) on the leading row.
        key = "cohe" if quantity in ("cohe", "cohem") else quantity
        data, _ = load_group(d + key + "_mkct.npz")
        t, y = data[case]
        if quantity == "cohem":
            y = y[1]
        elif quantity == "cohe":
            y = y[0]
        return t, y
    return load_npz(d + f"{quantity}_{tag or method + '_' + case}.npz")


def mre(prefix: str, method: str, case: str, window: float = None,
        tag: str = None) -> float:
    """Mean relative error of ``method`` against HEOM (fraction, not %)."""
    tf = window if window is not None else \
        parse_xlims(load_config(prefix)["xlims"], reorder = True)[0][1]
    total = 0.0
    for quantity, comp in OBSERVABLES:
        th, yh = load_npz("./output/data/" + prefix + f"/{quantity}_heom.npz")
        if comp is not None:
            yh = yh[:, comp]
        m = th <= tf
        t = th[m]
        ts, ys = _load(prefix, method, case, quantity, tag)
        if comp is not None:
            ys = ys[:, comp]
        yi = np.interp(t, ts, ys.real) + 1j * np.interp(t, ts, ys.imag)
        yhr = yh[m]
        den = np.linalg.norm(yhr)
        total += np.linalg.norm(yi - yhr) / den if den > 0 else 0.0
    return total / len(OBSERVABLES)
