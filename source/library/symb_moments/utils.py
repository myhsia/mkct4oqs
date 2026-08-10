import numpy as np
from typing import Union


def parse_reps(m_list):
    m_set = sorted(list(set(m_list)))
    m_reps = [0] * len(m_set)
    for ii, m in enumerate(m_set):
        for mm in m_list:
            if m == mm:
                m_reps[ii] += 1
    return m_set, m_reps


def parse_coeffs(
    coeffs: list[float], 
    linear: bool = True,
    quadratic: bool = False
) -> list[float]:
    # Remove leading continuous zeros
    trimmed = np.trim_zeros(coeffs, 'f')
    # Edge case: if input was all zeros, H_SB = V q
    edge_coeffs = [1.0, 0.0]
    if not trimmed:
        trimmed = np.array(edge_coeffs)
    if quadratic and linear:
        # Return the last 3 elements: [alp2, alp1, alp0]
        return np.array(trimmed[-3:])
    elif quadratic:
        # Return alp2 only
        alp2 = trimmed[-3] if len(trimmed) >= 3 else 0.0
        return np.array([alp2, 0.0, 0.0])
    else:
        # Return edge_coeffs for the default (including only-linear) case
        return np.array(edge_coeffs)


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
    "z": np.array([[1,   0], [0,  -1]], dtype = np.complex128)
}
def Pauli(arg: Union[str, slice]) -> Union[np.ndarray, list[np.ndarray]]:
    """Returns Pauli matrix for 'x', 'y', 'z', or a list of all for ':'."""
    if arg == ":" or arg == slice(None):
        return [m.copy() for m in _PAULI_DICT.values()]
    key = str(arg).lower()
    if key in _PAULI_DICT:
        return _PAULI_DICT[key].copy()
    raise ValueError(
        f"Invalid Pauli label '{arg}': Must be 'x', 'y', 'z', or ':'.")
    


def basis(d: int, n: int, kind: str = "ket") -> np.ndarray:
  """Generates a quantum basis state vector or operator in d dimensions.
  Parameters:
      d (int): Hilbert space dimension
      n (int): State index (0 <= n < d)
      kind (str): Output format: 'ket' (|n>), 'bra' (<n|), or 'ketbra' (|n><n|)
  """
  if not (0 <= n < d):
    raise ValueError(f"Index n = {n} must satisfy 0 <= n < {d}")

  # Base column vector |n> with complex dtype for general quantum mechanics
  k = np.zeros((d, 1), dtype = complex)
  k[n, 0] = 1.0
  kind = kind.lower()
  if kind == "ket":
    return k               # Shape: (d, 1)
  elif kind == "bra":
    return k.conj().T      # Shape: (1, d)
  elif kind == "ketbra":
    return k @ k.conj().T  # Shape: (d, d)
  else:
    raise ValueError("kind must be 'ket', 'bra', or 'ketbra'")


def tab_str(s, N = 80, char = '=', border = '!'):
    n = len(s)
    n_left = (N - n - 4) // 2
    n_right = N - n - 4 - n_left
    return border + char * n_left + ' ' + s + ' ' + char * n_right + border
