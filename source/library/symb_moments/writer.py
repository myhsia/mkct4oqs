import numpy as np
import os
from typing import Literal
from pathlib import Path
from fsutils import ensure_dir


class MomentsWriter:
    def __init__(
        self, dir, flag,
        projection: Literal["scalar", "matrix"] = "scalar"
    ):
        filename  = "corr_" if projection == "scalar" else "pop_"
        filename += flag + ".dat"
        filepath  = Path(os.path.join(dir, filename))
        ensure_dir(filepath.parent)
        self.filepath = filepath
        self.f = open(filepath, 'w')

        # write the header
        if flag.startswith("moments_"):
            RE_str = "Re[Omega_n]"
            IM_str = "Im[Omega_n]"
        elif flag.startswith("auxmoments_"):
            RE_str = "Re[auxOmega_n]"
            IM_str = "Im[auxOmega_n]"
        else:
            raise ValueError(f"Invalid flag {flag}. Available flags are \
                               'moments_qhm',        \
                               'moments_chm',        \
                               'moments_qah',        \
                               'moments_cah',        \
                               'auxmoments_qhm',     \
                               'auxmoments_chm',     \
                               'auxmoments_qah', and \
                               'auxmoments_cah'.")

        self.HEADER = f"# {RE_str:>18} {IM_str:>20}\n"

        # write the header
        self.f.write(self.HEADER)

    def write_line(self, val):
        if np.isscalar(val):
            re, im = np.real(val), np.imag(val)
            re_str = f"{re:20.10E}"
            im_str = f"{im:20.10E}"
            self.f.write(f"{re_str} {im_str}\n")
        else:
            s = ''
            for v in val:
                re, im = np.real(v), np.imag(v)
                re_str = f"{re:20.10E}"
                im_str = f"{im:20.10E}"
                s += f"{re_str} {im_str} "
            s = s[:-1]
            self.f.write(f"{s}\n")
        # Manually flush the buffer
        self.f.flush()

    def close(self):
        self.f.close()
