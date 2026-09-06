import numpy as np
from typing import Tuple
from matools import Pauli, basis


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
