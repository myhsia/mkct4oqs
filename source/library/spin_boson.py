import numpy as np
from typing import Tuple
from symb_moments.utils import Pauli, basis


def spin_boson_system(
    model: str = "LSBM", 
    ws: float = 1.0, 
    Omega: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Hamiltonian & Coupling Generator for the Spin-Boson Model variants.
    Parameters:
      bar   (str):   Model variant ('LSBM' / 'SBM' or 'QSBM' / 'QSB').
      ws    (float): Energy gap / bias parameter (omega_s).
      Omega (float): Tunneling amplitude (default: 0.0).

    Returns:
        Tuple[np.ndarray, np.ndarray]: (H_sys, V) as (2, 2) complex arrays.
    """
    model = str(model).upper()
    if model in ("LSBM", "SBM", "SSBM"):
        # Pauli matrices
        V     = 0.5 * Pauli("z")
        H_sys = 0.5 * Pauli("z") * ws + Omega * Pauli("x")
    elif model in ("QSBM", "QSB"):
        # |1⟩⟨1| projection operator
        kb_11 = basis(d = 2, n = 1, kind = "ketbra")
        V     = kb_11
        H_sys = kb_11 * ws
    else:
        raise ValueError(f"Unknown model '{model}'. Available: 'LSBM', 'QSBM'.")
    return H_sys, V
