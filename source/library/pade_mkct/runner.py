import numpy as np
from pathlib import Path


def do_fft(t, y, zero_padding = 0, nblocks = 20, inversew: bool = False):
    dt = t[1] - t[0]
    if zero_padding > 0:
        y_blockd = np.array_split(y, nblocks)
        y_blockd_avg = np.array([np.mean(y_block) for y_block in y_blockd])
        y_last = y_blockd_avg[-1]
        y_first = y[0]
        rate_est = (np.abs(y_last) - np.abs(y_first)) / (t[-1] - t[0])

        zeros = y_last * np.exp(np.arange(1, zero_padding + 1)  * rate_est * dt)
        y = np.concatenate((y, zeros))

    w = np.fft.fftfreq(len(y), t[1] - t[0]) * 2 * np.pi
    w = np.fft.fftshift(w)

    Y = np.fft.fft(y)
    Y = np.fft.fftshift(Y) * dt
    return -w if inversew else w, Y

def load_npz(path):
    data = np.load(path)
    return data["t"], data["y"]


def save_time(t, Y, directory, filename, identifier = "",
              compress: bool = False) -> None:
    filepath = Path(directory) / filename
    filepath.parent.mkdir(parents = True, exist_ok = True)
    if compress:
        np.savez(filepath, t = np.asarray(t), y = np.asarray(Y),
                 identifier = np.array(identifier))
        return
    if np.iscomplexobj(Y):
        datout = np.column_stack((t, Y.real, Y.imag))
        header_list = (["t", "Re", "Im"] if identifier == "" else
                       ["t", f"Re[{identifier}]", f"Im[{identifier}]"])
    else:
        Y = np.asarray(Y)
        Y = Y[:, None] if Y.ndim == 1 else Y
        datout = np.column_stack((t, Y))
        prefix  = identifier if identifier else "Y"
        header_list = ["t"] + [f"{prefix}{i}" for i in range(Y.shape[1])]
    fmt = "%15.6e" * datout.shape[1]
    header = f"{header_list[0]:>13}" + "".join(f"{h:>15}" for h in header_list[1:])
    np.savetxt(filepath, datout, fmt = fmt, header = header)
