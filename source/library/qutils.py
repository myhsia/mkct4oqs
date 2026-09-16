"""Quantum utilities: operators/states and the spin-boson model."""
import numpy as np
from numba import njit
from typing import Union, Tuple


def _comm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.dot(A, B) - np.dot(B, A)

def comm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if B.ndim == 2:
        return _comm(A, B)
    elif B.ndim == 3:
        return np.array([_comm(A, b) for b in B])


_PAULI_DICT = {
    "x": np.array([[0,   1], [1,   0]], dtype = np.complex128),
    "y": np.array([[0, -1j], [1j,  0]], dtype = np.complex128),
    "z": np.array([[1,   0], [0,  -1]], dtype = np.complex128),
    "+": np.array([[0,   1], [0,   0]], dtype = np.complex128),
    "-": np.array([[0,   0], [1,   0]], dtype = np.complex128),
}
def Pauli(arg: str) -> np.ndarray:
    """Returns the Pauli matrix for 'x', 'y', 'z', '+', or '-'."""
    key = str(arg).lower()
    if key in _PAULI_DICT:
        return _PAULI_DICT[key].copy()
    raise ValueError(
        f"Invalid Pauli label '{arg}': Must be 'x', 'y', 'z', '+', or '-'.")


def basis(d: int, n: Union[int, Tuple[int, int]],
          kind: Union[str, None] = None) -> np.ndarray:
    """Generates a quantum basis state vector or operator in d dimensions.
    Parameters:
        d (int): Hilbert space dimension
        n (int | (int, int)): State index.
            For 'ket'/'bra', n must be an int with 0 <= n < d.
            For 'ketbra', n may be an int or a 2-tuple producing |i><j|.
        kind (str | None): Output format: 'ket', 'bra', or 'ketbra'.
            Defaults to 'ketbra' when n is a 2-tuple, otherwise 'ket'.
    """
    if kind is None:
        kind = "ketbra" if isinstance(n, tuple) else "ket"
    kind = kind.lower()
    if kind in ("ket", "bra"):
        if not isinstance(n, (int, np.integer)):
            raise TypeError(f"For kind = '{kind}', n must be an int, got {n!r}")
        if not (0 <= n < d):
            raise ValueError(f"Index n = {n} must satisfy 0 <= n < {d}")
        # Base column vector |n> with complex dtype for general QM
        k = np.zeros((d, 1), dtype = complex)
        k[n, 0] = 1.0
        return k if kind == "ket" else k.conj().T  # Shape: (d, 1) or (1, d)
    elif kind == "ketbra":
        if isinstance(n, tuple):
            if len(n) != 2:
                raise ValueError(
                    "For kind = 'ketbra', n must be an int or 2-tuple")
            i, j = n
        else:
            if not isinstance(n, (int, np.integer)):
                raise TypeError(
                    "For kind = 'ketbra', n must be an int or 2-tuple")
            i = j = n
        if not (0 <= i < d) or not (0 <= j < d):
            raise ValueError(
                f"Indices ({i}, {j}) must each satisfy 0 <= k < {d}")
        ki = np.zeros((d, 1), dtype = complex)
        ki[i, 0] = 1.0
        kj = np.zeros((d, 1), dtype = complex)
        kj[j, 0] = 1.0
        return ki @ kj.conj().T  # Shape: (d, d)
    else:
        raise ValueError("kind must be 'ket', 'bra', or 'ketbra'")


def qubit(theta: float = 0.0, phi: float = 0.0,
          kind: str = "ket") -> np.ndarray:
    """Standard qubit state on the Bloch sphere.
    |psi(theta, phi)> = cos(theta/2)|0> + e^{i phi} sin(theta/2)|1>,
    with Bloch vector (sin theta cos phi, sin theta sin phi, cos theta).
    Parameters:
        theta (float): Polar angle, 0 <= theta <= pi.
        phi   (float): Azimuthal angle, 0 <= phi < 2 pi.
        kind  (str):   'ket', 'bra', or 'ketbra' (returns |psi><psi|).
    """
    if not (0.0 <= theta <= np.pi):
        raise ValueError(f"theta must be in [0, pi], got {theta}")
    if not (0.0 <= phi < 2 * np.pi):
        raise ValueError(f"phi must be in [0, 2 pi), got {phi}")
    kind = kind.lower()
    psi = np.array([[np.cos(theta/2)],
                    [np.exp(1j * phi) * np.sin(theta/2)]], dtype = complex)
    if kind == "ket":
        return psi
    if kind == "bra":
        return psi.conj().T
    if kind == "ketbra":
        return psi @ psi.conj().T
    raise ValueError("kind must be 'ket', 'bra', or 'ketbra'")


def spin_boson(
    model: str = "LSBM", 
    ws: float = 1.0, 
    Omega: float = 0.0,
    nohalf: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Hamiltonian & Coupling Generator for the Spin-Boson Model variants.
    Parameters:
      model  (str):     Model variant ('LSBM' / 'SBM' or 'QSBM' / 'QSB').
      ws     (float):   Energy gap / bias parameter (omega_s).
      Omega  (float):   Tunneling amplitude (default: 0.0).
      nohalf (boolean): Double H_sys and V under 'LSBM', or
                        double H_sys only under 'QSBM'.

    Returns:
        Tuple[np.ndarray, np.ndarray]: (H_sys, V) as (2, 2) complex arrays.
    """
    model = str(model).upper()
    if model in ("LSBM", "SBM", "SSBM"):
        # Pauli matrices
        V     = Pauli("z") * 0.5
        H_sys = Pauli("z") * 0.5 * ws + Pauli("x") * 0.5 * Omega
        if nohalf:
            V, H_sys = V * 2, H_sys * 2
    elif model in ("QSBM", "QSB"):
        # |1⟩⟨1| projection operator
        kb_01 = basis(d = 2, n = (0, 1), kind = "ketbra")
        kb_10 = basis(d = 2, n = (1, 0), kind = "ketbra")
        kb_11 = basis(d = 2, n = 1,      kind = "ketbra")
        V     = kb_11
        H_sys = kb_11 * ws + 0.5 * Omega * (kb_01 + kb_10)
        if nohalf:
            H_sys *= 2
    else:
        raise ValueError(f"Unknown model '{model}'. Available: 'LSBM', 'QSBM'.")
    return H_sys, V


@njit
def get_expval_ABrho0(C: np.ndarray,
                      A: np.ndarray,
                      B_rho0: np.ndarray,
                      basis_list: np.ndarray) -> np.ndarray:
    """
    Compute ⟨A(t) B(0)⟩ = Tr[Aρ(t)] given
    C:          (Nt, dim2, dim2)  Liouville-space correlation matrices
    A:                (dim, dim)  Operator A in Hilbert space
    B_rho0:           (dim, dim)  Operator B·ρ(0) in Hilbert space
    basis_list: (dim2, dim, dim)  Liouville basis |i><j|
    """
    dim2 = C.shape[1]
    assert dim2 == len(basis_list), \
        "The dimension of C and basis_list should match."
    aa = np.zeros(dim2, dtype = np.complex128)
    bb = np.zeros(dim2, dtype = np.complex128)
    # project A and B_rho0 onto Liouville basis
    for i in range(dim2):
        # A wrong formula for Pupulation/autocorr/xingcorr at first
        # aa[i] = np.trace(np.dot(A, basis_list[i]))
        # bb[i] = np.trace(np.dot(B_rho0, basis_list[i].T.conj()))
        aa[i] = np.trace(np.dot(A, basis_list[i].T.conj()))
        bb[i] = np.trace(np.dot(basis_list[i], B_rho0))
    Nt = C.shape[0]
    res = np.zeros(Nt, dtype = np.complex128)
    for t_idx in range(Nt):
        for j in range(dim2):
            for k in range(dim2):
                res[t_idx] += aa[j] * C[t_idx, j, k] * bb[k]
    return res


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
