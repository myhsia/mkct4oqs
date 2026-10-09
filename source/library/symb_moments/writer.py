import numpy as np
import os
from typing import Literal
from pathlib import Path
from fsutils import moments_filename, save_moments


class MomentsWriter:
    """Accumulate moments and save them as a native ``.npz`` array on close.

    ``write_line`` appends one order's value without flattening, so a matrix
    projection yields a ``(n_moments, d, d)`` complex array and a scalar
    projection a ``(n_moments,)`` array.
    """

    def __init__(
        self, dir, case,
        projection: Literal["scalar", "matrix"] = "scalar",
        aux: bool = False,
    ):
        filename = moments_filename(case, projection, aux)
        self.filepath = Path(os.path.join(dir, filename))
        self._rows = []

    def write_line(self, val):
        self._rows.append(np.asarray(val))

    def close(self):
        save_moments(self.filepath, np.stack(self._rows))
