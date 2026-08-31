import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))
from joblib import Parallel, delayed, parallel_config
from typing import List, Callable, Literal
from symb_moments.sb_general_term import SBGeneralTerm
from symb_moments.bath_polynomial import BathPolynomial


def apply_iLv(
    terms: List[SBGeneralTerm],
    Hs: np.ndarray,
    V: np.ndarray,
    A: List[np.ndarray],
    sigma_0: np.ndarray,
    theta_func: Callable[[int], complex],
    eta_func: Callable[[int], complex],
    expval_func: Callable[[str], complex],
    poly_coeffs: List[complex] = None,
    njobs: int = -1,
    innermax: int = 1,
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    projection: Literal["scalar", "matrix"] = "scalar"
) -> List[SBGeneralTerm]:

    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0] # meaning H_SB = V q

    def single_term_iLv(term: SBGeneralTerm) -> List[SBGeneralTerm]:
        return term.apply_iLv(
            poly_coeffs, Hs, V, A, theta_func,
            quantum = quantum, anharmon = anharmon, beta = beta)

    def single_term_proj(term: SBGeneralTerm) -> complex:
        return term.project_to_A(
            A, sigma_0, expval_func, projection = projection)

    with parallel_config(backend = "loky", inner_max_num_threads = innermax):
        tmp = Parallel(n_jobs = njobs, return_as = 'generator_unordered')(
            delayed(single_term_iLv)(term) for term in terms)

    new_terms = [item for sublist in tmp for item in sublist]
    new_terms = SBGeneralTerm.combine(new_terms)

    for term in new_terms:
        term.bathpoly.sort()

    with parallel_config(backend = "loky", inner_max_num_threads = innermax):
        tmp = Parallel(n_jobs = njobs, return_as = 'generator_unordered')(
            delayed(single_term_proj)(term) for term in new_terms)
    Omega_n = sum(tmp)

    return new_terms, Omega_n


def apply_QiLv(
    iLv_QiLv_nth_mu: List[SBGeneralTerm],
    auxOmega: complex,
    Hs: np.ndarray,
    V: np.ndarray,
    mu: np.ndarray,
    sigma_0: np.ndarray,
    theta_func: Callable[[int], complex],
    eta_func: Callable[[int], complex],
    expval_func: Callable[[str], complex],
    poly_coeffs: List[complex] = None,
    njobs: int = -1,
    innermax: int = 1,
    quantum: bool = True,
    anharmon: float = 0.0,
    beta: float = 1.0,
    projection: Literal["scalar", "matrix"] = "scalar"
) -> List[SBGeneralTerm]:
    p_term = SBGeneralTerm(op = -mu*auxOmega, bathpoly = BathPolynomial())
    QiLv_QiLv_n_mu = SBGeneralTerm.combine_pure_system(iLv_QiLv_nth_mu, p_term)
    return apply_iLv(QiLv_QiLv_n_mu,
                     Hs, V, mu, sigma_0,
                     theta_func, eta_func, expval_func,
                     poly_coeffs = poly_coeffs,
                     njobs = njobs, innermax = innermax,
                     quantum = quantum, anharmon = anharmon, beta = beta,
                     projection = projection)
