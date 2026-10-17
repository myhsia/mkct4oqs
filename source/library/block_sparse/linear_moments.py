# %%
import numpy as np
from joblib import Parallel, delayed, parallel_config

from bath_mode import BathMode
from bath_polynomial import BathPolynomial
from sb_general_term import SBGeneralTerm   
from utils import tab_str
from apply_iLv import apply_iLv, apply_QiLv
from writer import MomentsWriter

import time
from typing import List, Tuple, Callable
from copy import deepcopy
        
        
def linear_moments(
    Nmax_Omega: int,
    Nmax_tilde_Omega: int,
    Hs: np.ndarray,
    V: np.ndarray,
    mu: np.ndarray,
    sigma_0: np.ndarray,
    theta_func: Callable[[int], complex],
    eta_func: Callable[[int], complex],
    expval_func: Callable[[str], complex],
    njobs: int=-1,
    innermax: int=1,
) -> None:
    # The zeroth order term, the mu operator
    zeroth_terms = [SBGeneralTerm(op=mu, bathpoly=BathPolynomial())]

    # The iLv_nth_mu terms
    iLv_nth_mu = deepcopy(zeroth_terms)

    # The QiLv_nth_mu terms
    QiLv_nth_mu = deepcopy(zeroth_terms)
    
    # The iLv_QiLv_nth_mu terms
    iLv_QiLv_nth_mu, tilde_Omega_n = apply_iLv(
        QiLv_nth_mu, 
        Hs, V, mu, sigma_0, 
        theta_func, eta_func, expval_func,
        njobs, innermax)  # iLv (QiLv)^n mu, n = 0 at this point
    
    # On-the-fly writers
    # K1Writer = MomentsWriter("K1_n.dat", flag='K1n')
    tildeOmegaWriter = MomentsWriter("tilde_moments.dat", flag='tilde_moments')
    OmegaWriter = MomentsWriter("moments.dat", flag='moments')
    
    print("Start Computing moments Omega_n and tilde_Omega_n")
    print()

    Nmax = max(Nmax_Omega, Nmax_tilde_Omega)
    start_prog = time.perf_counter()
    print(tab_str("Timings"))
    for order in range(1, Nmax+1): 
        if order <= Nmax_Omega:
            start = time.perf_counter()
            iLv_nth_mu, Omega_n = apply_iLv(
                iLv_nth_mu, 
                Hs, V, mu, sigma_0, 
                theta_func, eta_func, expval_func,
                njobs, innermax)  
            time_comm_and_project_Omega = time.perf_counter() - start   
            OmegaWriter.write_line(Omega_n)

            # logging
            sheader = f"[Omega_{order:02d}]: "
            # stime = f"Terms = {len(iLv_nth_mu):8d}. Time = {(time_comm_Omega + time_project_Omega):8.1f}"
            stime = f"Terms = {len(iLv_nth_mu):8d}. Time = {(time_comm_and_project_Omega):8.1f}"
            s = f"{sheader:>20s}{stime:<}"
            print(tab_str(s, char=' '))

        if order <= Nmax_tilde_Omega:
            start = time.perf_counter()
            iLv_QiLv_nth_mu, tilde_Omega_n = apply_QiLv(
                iLv_QiLv_nth_mu, tilde_Omega_n, 
                Hs, V, mu, sigma_0, 
                theta_func, eta_func, expval_func,
                njobs, innermax)  
            time_comm_and_proj_K1 = time.perf_counter() - start
            tildeOmegaWriter.write_line(tilde_Omega_n)
            sheader = f"[tilde_Omega_{order:02d}]: "
            stime = f"Terms = {len(iLv_QiLv_nth_mu):8d}. Time = {time_comm_and_proj_K1:8.1f}"
            s = f"{sheader:>20s}{stime:<}"
            print(tab_str(s, char=' '))
    bottom = "!" + "=" * 71 + "!"
    print(bottom)

    # Close the writers
    OmegaWriter.close()
    tildeOmegaWriter.close()

    # Total time for the program
    total_time = time.perf_counter() - start_prog
    print(f"Total time elapsed: {total_time:.2f} seconds") 
    
            