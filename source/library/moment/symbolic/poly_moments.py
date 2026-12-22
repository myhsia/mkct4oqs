import numpy as np
import time
from typing import List, Callable, Optional
from copy import deepcopy
from fsutils import tab_str
from qutils import detect_projection
from moment import cpu_agg
from moment.bath_polynomial import BathPolynomial
from moment.symbolic.sb_general_term import SBGeneralTerm
from moment.symbolic.apply_iLv import apply_iLv
from moment.symbolic.writer import MomentsWriter


def poly_moments(
    Nmax_Omega: int,
    njobs: int,
    innermax: int,
    Hs: np.ndarray,
    V: np.ndarray,
    A: List[np.ndarray],
    sigma_0: np.ndarray,
    poly_coeffs: List[complex],
    theta_func: Callable[[int], complex],
    eta_func: Callable[[int], complex],
    expval_func: Callable[[str], complex],
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    timing: Optional[list] = None,
) -> np.ndarray:
    """Compute the moments of polynomial bath interaction
        H = Hs + Hb + V (a_0 + a_1 x + a_2 x^2 + ... + a_n x^n)
    This script returns the moments without any IO, so the driver writes them
    in the canonical moments archive:
        - moments.{mat,scl}.npz: Omega moments, matrix (mat) or scalar (scl)
          projection, one array per case.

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
        Nmax_Omega (int): maximum order of Omega_n to compute
        njobs (int): number of jobs for parallel computation
        innermax (int): maximum number of threads for each job
        Hs (np.ndarray): the system Hamiltonian
        V (np.ndarray): the system-bath interaction mode
        A (np.ndarray): the interested system operator
        sigma_0 (np.ndarray): the initial system density matrix
        poly_coeffs (List[complex]): bath polynomial coefficients in reverse order (numpy convention)
        theta_func (Callable[[int], complex]): theta function
        eta_func (Callable[[int], complex]): eta function
        expval_func (Callable[[str], complex]): expectation value wrapper function
    """
    # Define new Hs' = Hs + a_0 V
    Hsp = Hs + poly_coeffs[-1] * V
    cpu_agg.reset()
    t_cpu = time.process_time()
    t_wall = time.perf_counter()

    def cpu_since():
        return time.process_time() - t_cpu + cpu_agg.extra()

    # Infer the projection mode from the shapes of A and sigma_0
    projection = detect_projection(A, sigma_0)

    # The zeroth order term, the mu operator
    zeroth_terms = [SBGeneralTerm(op = np.asarray(A), bathpoly = BathPolynomial())]

    # The iLv_nth_mu terms
    iLv_nth_mu = deepcopy(zeroth_terms)

    # On-the-fly writer
    do_Omega = Nmax_Omega > 1
    if do_Omega:
        OmegaWriter = MomentsWriter()
        print("Start Computing moments Ω[n]",
              "(Scalar moments)\n" if projection == "scalar" else \
              "(Matrix moments)\n" )
    else:
        print("Warning: Calculation of moments has been halted\n")

    start_prog = time.perf_counter()
    if timing is not None:
        timing.append((0, cpu_since(), time.perf_counter() - t_wall))
    case_str = {
        (True,  True):  "Quantum-Anharmonic Case"  ,
        (True,  False): "Quantum-Harmonic Case"    ,
        (False, True):  "Classical-Anharmonic Case",
        (False, False): "Classical-Harmonic Case"  ,
    }[(quantum, anharmon != 0.0)]
    print(tab_str(f"Timings ({case_str})"))
    for order in range(1, Nmax_Omega + 1):
        if do_Omega:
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
            if timing is not None:
                timing.append((order, cpu_since(),
                               time.perf_counter() - t_wall))
            # logging
            s = "Ω"                                                     \
                + f"[{order:02d}/{Nmax_Omega:02d}]:"                    \
                + " " * 8 + f"Terms = {len(iLv_nth_mu):8d}"             \
                + " " * 8 + f"Time = {time_comm_and_project_Omega:8.1f}s."
            print(tab_str(s, char = ' '))

    bottom = "!" + "=" * 78 + "!"
    print(bottom)

    # Close the writer: the stacked (n_moments,) or (n_moments, d, d) array
    moments = OmegaWriter.close() if do_Omega else None

    # Total time for the program
    total_time = time.perf_counter() - start_prog
    print(f"Total time elapsed: {total_time:.2f} seconds\n")
    return moments
