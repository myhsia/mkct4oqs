import os
import time
import numpy as np
from joblib import Parallel, delayed, parallel_config
from typing import List, Callable
from moment import cpu_agg
from moment.symbolic.sb_general_term import SBGeneralTerm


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
) -> List[SBGeneralTerm]:

    if poly_coeffs is None:
        poly_coeffs = [1.0, 0.0] # meaning H_SB = V q

    # A child process's process_time is invisible to the parent, so each task
    # returns the CPU it spent and the parent adds it to the aggregate.  With
    # n_jobs == 1 joblib runs the task in-process and the parent already counts
    # it, so the returned delta is ignored.
    n_workers = njobs if njobs and njobs > 0 else (os.cpu_count() or 1)

    def single_term_iLv(term: SBGeneralTerm):
        t0 = time.process_time()
        out = term.apply_iLv(
            poly_coeffs, Hs, V, A, theta_func,
            quantum = quantum, anharmon = anharmon, beta = beta)
        return out, time.process_time() - t0

    def single_term_proj(term: SBGeneralTerm):
        t0 = time.process_time()
        out = term.project_to_A(A, sigma_0, expval_func)
        return out, time.process_time() - t0

    with parallel_config(backend = "loky", inner_max_num_threads = innermax):
        tmp = Parallel(n_jobs = njobs, return_as = 'generator_unordered')(
            delayed(single_term_iLv)(term) for term in terms)
        new_terms = []
        for sublist, dt in tmp:
            if n_workers > 1:
                cpu_agg.add(dt)
            new_terms.extend(sublist)
    new_terms = SBGeneralTerm.combine(new_terms)

    for term in new_terms:
        term.bathpoly.sort()

    with parallel_config(backend = "loky", inner_max_num_threads = innermax):
        tmp = Parallel(n_jobs = njobs, return_as = 'generator_unordered')(
            delayed(single_term_proj)(term) for term in new_terms)
        Omega_n = 0
        for val, dt in tmp:
            if n_workers > 1:
                cpu_agg.add(dt)
            Omega_n += val

    return new_terms, Omega_n

