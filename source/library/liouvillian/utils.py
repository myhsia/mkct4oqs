import numpy as np


def parse_reps(m_list):
    m_set = sorted(list(set(m_list)))
    m_reps = [0] * len(m_set)
    for ii, m in enumerate(m_set):
        for mm in m_list:
            if m == mm:
                m_reps[ii] += 1
    return m_set, m_reps


def _comm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.dot(A, B) - np.dot(B, A) 

def comm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if B.ndim == 2:
        return _comm(A, B)
    elif B.ndim == 3:
        return np.array([_comm(A, b) for b in B])

_PAULI_DICT = {
    "x": np.array([[0, 1],   [1, 0]],  dtype = np.complex128),
    "y": np.array([[0, -1j], [1j, 0]], dtype = np.complex128),
    "z": np.array([[1, 0],   [0, -1]], dtype = np.complex128)
}
def Pauli(label: str) -> np.ndarray:
    key = str(label).lower()
    if key not in _PAULI_DICT:
        raise ValueError("Invalid Pauli label '{label}': Not 'x', 'y', or 'z'.")
    return _PAULI_DICT[key].copy()


def tab_str(s, N = 80, char = '=', border = '!'):
    n = len(s)
    n_left = (N - n - 4) // 2
    n_right = N - n - 4 - n_left
    return border + char * n_left + ' ' + s + ' ' + char * n_right + border
