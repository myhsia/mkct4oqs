import numpy as np


class MomentsWriter:
    """Accumulate moments in memory, one order at a time.

    ``write_line`` appends one order's value without flattening, so ``close``
    returns a ``(n_moments, d, d)`` complex array for the matrix projection or
    a ``(n_moments,)`` array for the scalar one; the driver writes it in the
    canonical moments archive.
    """

    def __init__(self):
        self._rows = []

    def write_line(self, val):
        self._rows.append(np.asarray(val))

    def close(self):
        return np.stack(self._rows)
