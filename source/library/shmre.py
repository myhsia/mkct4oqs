"""Accuracy of a reference method against HEOM.

The metric follows the Padé-order scan: for each observable the relative
``L2`` error over the calculation window, averaged over six observables (the
real parts of ``P0``, ``P1``, the autocorrelation and the cross-correlation,
and the imaginary parts of the latter two)::

    E_i   = || y_i - y_i^HEOM ||_2 / || y_i^HEOM ||_2
    MRE   = (1/6) sum_i E_i

``mre`` returns the fraction; multiply by 100 for the percentage used in the
Padé scan tables.
"""
import warnings

import numpy as np

from fsutils import load_npz, load_group, load_config
from pltools import parse_xlims

# ``(prefix, quantity)`` already warned about an over-long HEOM reference
_WARNED = set()

# (quantity, component, part): the six observables of the comparison
OBSERVABLES = (("pop", 0, "real"), ("pop", 1, "real"),
               ("corr", None, "real"), ("corr", None, "imag"),
               ("xorr", None, "real"), ("xorr", None, "imag"))


def _load(prefix: str, method: str, case: str, quantity: str,
          tag: str = None):
    """``(t, y)`` of one observable for one ``(method, case)``."""
    d = "./output/data/" + prefix + "/"
    if method == "mkct":
        # The MKCT archives are grouped by quantity: one (t, y) per case.
        data, _ = load_group(d + quantity + "_mkct.npz")
        return data[case]
    return load_npz(d + f"{quantity}_{tag or method + '_' + case}.npz")


def mre(prefix: str, method: str, case: str, window: float = None,
        tag: str = None) -> float:
    """Mean relative error of ``method`` against HEOM (fraction, not %)."""
    tf = window if window is not None else \
        parse_xlims(load_config(prefix)["xlims"], reorder = True)[0][1]
    total = 0.0
    for quantity, comp, part in OBSERVABLES:
        th, yh = load_npz("./output/data/" + prefix + f"/{quantity}_heom.npz")
        if th[-1] > tf * (1.0 + 1e-6) and (prefix, quantity) not in _WARNED:
            _WARNED.add((prefix, quantity))
            warnings.warn(
                f"[{prefix}/{quantity}] HEOM reference reaches t={th[-1]:g} but "
                f"the metric window is [0, {tf:g}] (config xlims); the extra "
                f"range is ignored.", stacklevel = 2)
        if comp is not None:
            yh = yh[:, comp]
        m = th <= tf
        t = th[m]
        ts, ys = _load(prefix, method, case, quantity, tag)
        if comp is not None:
            ys = ys[:, comp]
        yi = np.interp(t, ts, ys.real) + 1j * np.interp(t, ts, ys.imag)
        yhr, yir = getattr(yh[m], part), getattr(yi, part)
        den = np.linalg.norm(yhr)
        total += np.linalg.norm(yir - yhr) / den if den > 0 else 0.0
    return total / len(OBSERVABLES)
