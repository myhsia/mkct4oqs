import numpy as np
import time
from math import ceil, floor
from typing import List, Tuple, Callable
from copy import deepcopy
from symb_moments.bath_mode import BathMode
from symb_moments.bath_polynomial import BathPolynomial
from symb_moments.sb_general_term import SBGeneralTerm, detect_projection
from symb_moments.apply_iLv import apply_iLv, apply_QiLv
from symb_moments.writer import MomentsWriter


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

def tab_str(s, N = 80, char = '=', border = '!'):
    n = len(s)
    n_left = (N - n - 4) // 2
    n_right = N - n - 4 - n_left
    return border + char * n_left + ' ' + s + ' ' + char * n_right + border

def poly_moments(
    poly_coeffs: List[complex],
    Nmax_Omega: int,
    Nmax_auxOmega: int,
    Hs: np.ndarray,
    V: np.ndarray,
    A: List[np.ndarray],
    sigma_0: np.ndarray,
    theta_func: Callable[[int], complex],
    eta_func: Callable[[int], complex],
    expval_func: Callable[[str], complex],
    njobs: int = -1,
    innermax: int = 1,
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    dir: str = "./"
) -> None:
    """Compute the moments of polynomial bath interaction
        H = Hs + Hb + V (a_0 + a_1 x + a_2 x^2 + ... + a_n x^n)
    This script will return nothing but will always write the files:
        - moments_<case>.{mat,scl}.npz:
          Omega moments, matrix (mat) or scalar (scl) projection
        - auxmoments_<case>.{mat,scl}.npz:
          Psi (auxiliary) moments, matrix (mat) or scalar (scl) projection

    where <case> is qah, qhm, cah, or chm:
        - qah: Quantum   (Anharmonic)
        - qhm: Quantum   (Harmonic)
        - cah: Classical (Anharmonic)
        - chm: Classical (Harmonic)

    Matrix moments are stored as a native ``(n_moments, d, d)`` complex array;
    scalar moments as a ``(n_moments,)`` complex array (no flattening).

    The projection mode (``"scalar"`` or ``"matrix"``) is inferred from the
    shapes of ``A`` and ``sigma_0`` (see ``detect_projection``): a single
    operator paired with a single density matrix, or an operator list paired
    with the matching density-matrix list.

    Notice: will define Hs' = Hs + a_0 V since this term does not contribute to the bath hierarchy

    Args:
        poly_coeffs (List[complex]): bath polynomial coefficients in reverse order (numpy convention)
        Nmax_Omega (int): maximum order of Omega_n to compute
        Nmax_auxOmega (int): maximum order of auxOmega_n to compute
        Hs (np.ndarray): the system Hamiltonian
        V (np.ndarray): the system-bath interaction mode
        A (np.ndarray): the interested system operator
        sigma_0 (np.ndarray): the initial system density matrix
        theta_func (Callable[[int], complex]): theta function
        eta_func (Callable[[int], complex]): eta function
        expval_func (Callable[[str], complex]): expectation value wrapper function
        njobs (int, optional): number of jobs for parallel computation. Defaults to -1.
        innermax (int, optional): maximum number of threads for each job. Defaults to 1.
    """
    # Define new Hs' = Hs + a_0 V
    Hsp = Hs + poly_coeffs[-1] * V

    # Infer the projection mode from the shapes of A and sigma_0
    projection = detect_projection(A, sigma_0)

    # The zeroth order term, the mu operator
    zeroth_terms = [SBGeneralTerm(op = np.asarray(A), bathpoly = BathPolynomial())]

    # The iLv_nth_mu terms
    iLv_nth_mu = deepcopy(zeroth_terms)

    # The QiLv_nth_mu terms
    QiLv_nth_mu = deepcopy(zeroth_terms)

    # The iLv_QiLv_nth_mu terms
    iLv_QiLv_nth_mu, auxOmega_n = apply_iLv(
        QiLv_nth_mu,
        Hsp, V, A, sigma_0,
        theta_func, eta_func, expval_func,
        poly_coeffs,
        njobs, innermax,
        quantum = quantum,
        anharmon = anharmon, beta = beta)
        # iLv (QiLv)^n mu, n = 0 at this point

    # On-the-fly writers
    do_Omega    = Nmax_Omega    > 1
    do_auxOmega = Nmax_auxOmega > 1
    if quantum and anharmon != 0:
        case_flag = 'qah'
    elif quantum:
        case_flag = 'qhm'
    elif anharmon != 0:
        case_flag = 'cah'
    else:
        case_flag = 'chm'
    if do_auxOmega:
        auxOmegaWriter = MomentsWriter(dir  = dir, case = case_flag,
            projection = projection,   aux = True)
    if do_Omega:
        OmegaWriter    = MomentsWriter(dir  = dir, case = case_flag,
            projection = projection,   aux = False)

    if do_Omega and do_auxOmega:
        print("Start Computing moments Ω[n] and ℧[n]",
              "(Scalar moments)\n" if projection == "scalar" else \
              "(Matrix moments)\n" )
    elif do_Omega:
        print("Start Computing moments Ω[n]",
              "(Scalar moments)\n" if projection == "scalar" else \
              "(Matrix moments)\n" )
    elif do_auxOmega:
        print("Start Computing moments ℧[n]",
              "(Scalar moments)\n" if projection == "scalar" else \
              "(Matrix moments)\n" )
    else:
        print("Warning: Calculation of moments has been halted\n")

    Nmax = ceil(max(Nmax_Omega, Nmax_auxOmega))
    start_prog = time.perf_counter()
    case_str = {
        (True,  True):  "Quantum-Anharmonic Case"  ,
        (True,  False): "Quantum-Harmonic Case"    ,
        (False, True):  "Classical-Anharmonic Case",
        (False, False): "Classical-Harmonic Case"  ,
    }[(quantum, anharmon != 0.0)]
    print(tab_str(f"Timings ({case_str})"))
    for order in range(1, Nmax + 1):
        if do_Omega:
            if order <= Nmax_Omega:
                start = time.perf_counter()
                iLv_nth_mu, Omega_n = apply_iLv(
                    iLv_nth_mu,
                    Hsp, V, A, sigma_0,
                    theta_func, eta_func, expval_func,
                    poly_coeffs,
                    njobs, innermax,
                    quantum = quantum,
                    anharmon = anharmon, beta = beta)
                time_comm_and_project_Omega = time.perf_counter() - start
                OmegaWriter.write_line(Omega_n)
                # logging
                s = "Ω"                                                     \
                    + f"[{order:02d}/{ceil(Nmax_Omega):02d}]:"              \
                    + " " * 8 + f"Terms = {len(iLv_nth_mu):8d}"             \
                    + " " * 8 + f"Time = {time_comm_and_project_Omega:8.1f}s."
                print(tab_str(s, char = ' '))

        if do_auxOmega:
            if order <= Nmax_auxOmega:
                start = time.perf_counter()
                iLv_QiLv_nth_mu, auxOmega_n = apply_QiLv(
                    iLv_QiLv_nth_mu, auxOmega_n,
                    Hsp, V, A, sigma_0,
                    theta_func, eta_func, expval_func,
                    poly_coeffs,
                    njobs, innermax,
                    quantum = quantum,
                    anharmon = anharmon, beta = beta)
                time_comm_and_proj_K1 = time.perf_counter() - start
                auxOmegaWriter.write_line(auxOmega_n)
                # logging
                s = "℧"                                                      \
                    + f"[{order:02d}/{ceil(Nmax_auxOmega):02d}]:"            \
                    + " " * 8 + f"Terms = {len(iLv_QiLv_nth_mu):8d}"         \
                    + " " * 8 + f"Time = {time_comm_and_proj_K1:8.1f}s."
                print(tab_str(s, char = ' '))

    bottom = "!" + "=" * 78 + "!"
    print(bottom)

    # Close the writers
    if do_Omega:
        OmegaWriter.close()
    if do_auxOmega:
        auxOmegaWriter.close()

    # Total time for the program
    total_time = time.perf_counter() - start_prog
    print(f"Total time elapsed: {total_time:.2f} seconds\n")
