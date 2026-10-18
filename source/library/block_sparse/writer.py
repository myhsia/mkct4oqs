import numpy as np

class MomentsWriter:
    def __init__(self, filename, flag = 'moments'):
        self.filename = filename
        self.f = open(filename, 'w')

        # write the header
        if flag == 'tilde_moments':
            RE_str = "Re[tilde_Omega_n]"
            IM_str = "Im[tilde_Omega_n]"
        elif flag == 'moments':
            RE_str = "Re[Omega_n]"
            IM_str = "Im[Omega_n]"
        else:
            raise ValueError(f"Invalid flag {flag}. Available flags are 'K1n' and 'moments'.")

        self.HEADER = f"# {RE_str:>18} {IM_str:>20}\n"

        # write the header
        self.f.write(self.HEADER)

    def write_line(self, val):
        arr = np.atleast_1d(np.asarray(val, dtype = np.complex128)).ravel()
        parts = []
        for v in arr:
            parts.append(f"{np.real(v):20.10E}")
            parts.append(f"{np.imag(v):20.10E}")
        self.f.write(" ".join(parts) + "\n")
        # Manually flush the buffer
        self.f.flush()

    def close(self):
        self.f.close()