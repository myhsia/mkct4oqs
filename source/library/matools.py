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


def load_moments_mat(filename: str) -> np.ndarray:
    """
    Load moments.dat into an array of shape (n_moments, dim2, dim2)
    where dim2 = dim*dim.
    """
    data = np.loadtxt(filename)
    re = data[:, 0::2]
    im = data[:, 1::2]
    dim = int(re.shape[1]**0.5)
    res = (re + 1j * im).reshape((-1, dim, dim))
    return res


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
