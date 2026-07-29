import numpy as np


class MomentsWriter:
    def __init__(self, filename, flag):
        self.filename = filename
        self.f = open(filename, 'w')

        # write the header
        if flag   in ['moments_quantum',       'moments_classical',
                                               'moments_anharmonic']:
            RE_str = "Re[Omega_n]"
            IM_str = "Im[Omega_n]"
        elif flag in ['tilde_moments_quantum', 'tilde_moments_classical',
                                               'tilde_moments_anharmonic']:
            RE_str = "Re[tilde_Omega_n]"
            IM_str = "Im[tilde_Omega_n]"
        else:
            raise ValueError(f"Invalid flag {flag}. Available flags are \
                               'moments_quantum', \
                               'moments_classical', \
                               'moments_anharmonic', \
                               'tilde_moments_quantum', \
                               'tilde_moments_classical', and \
                               'tilde_moments_anharmonic.'")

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
