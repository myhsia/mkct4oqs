import sympy as sp
from dataclasses import dataclass
from typing import Callable


def parse_reps(m_list):
    m_set = sorted(list(set(m_list)))
    m_reps = [0] * len(m_set)
    for ii, m in enumerate(m_set):
        for mm in m_list:
            if m == mm:
                m_reps[ii] += 1
    return m_set, m_reps


def _parse_mode(mode):
    """Parse a mode token ``sig_n[:fam]`` into ``(sig, n, fam)``."""
    sig, rest = mode.split('_')
    if ':' in rest:
        n_str, fam_str = rest.split(':')
        fam = int(fam_str)
    else:
        n_str, fam = rest, 0
    return sig, int(n_str), fam


type_i2c = Callable[[int], complex]
def expval_BathPoly(
    bp_str: str,
    theta: type_i2c,
    eta: type_i2c,
    quantum: bool = True,
) -> complex:
    # get the string representation of the bath polynomial
    modes = bp_str.split()
    m_list = []
    n_list = []
    for mode in modes:
        sig, n, fam = _parse_mode(mode)
        if sig == 'ρ':
            m_list.append((n, fam))
        else:
            n_list.append((n, fam))

    m_list.sort()
    n_list.sort()

    # concatenate the repeated modes
    m_list, m_reps = parse_reps(m_list)
    n_list, n_reps = parse_reps(n_list)

    # get the number of position and momentum operators
    n = sum(m_reps) + sum(n_reps)

    # if the number of modes is odd, then the expectation value is zero
    if n % 2 != 0:
        return 0.0
    elif n == 0:
        return 1.0
    else:
        # generate the symbols for the generating function
        l_list = [sp.symbols(f'l_{i}') for i in range(len(m_list))]   # lambda list
        lp_list = [sp.symbols(f'lp_{i}') for i in range(len(n_list))] # lambda prime list

        # compute the expression for the generating function
        expo = 0
        eta_dict = {}
        theta_dict = {}
        # 1. Q-Q Generalized Covariances
        for i, (li, (mi, fi)) in enumerate(zip(l_list, m_list)):
            for j, (lj, (mj, fj)) in enumerate(zip(l_list, m_list)):
                key = (mi + mj, min(fi, fj), max(fi, fj))
                if key not in eta_dict:
                    eta_dict[key] = sp.symbols(
                        f'eta_{key[0]}_{key[1]}_{key[2]}', real = True)
                expo += li * lj * eta_dict[key] / 2
        # 2. P-P Covariances
        for i, (lpi, (ni, fi)) in enumerate(zip(lp_list, n_list)):
            for j, (lpj, (nj, fj)) in enumerate(zip(lp_list, n_list)):
                key = (ni + nj, min(fi, fj), max(fi, fj))
                if key not in eta_dict:
                    eta_dict[key] = sp.symbols(
                        f'eta_{key[0]}_{key[1]}_{key[2]}', real = True)
                expo += lpi * lpj * eta_dict[key] / 2
        # 3. Q-P Covariances (Quantum Commutator Cross-Terms)
        if quantum:
            for i, (li, (mi, fi)) in enumerate(zip(l_list, m_list)):
                for j, (lpj, (nj, fj)) in enumerate(zip(lp_list, n_list)):
                    key = (mi + nj, fi, fj)
                    if key not in theta_dict:
                        theta_dict[key] = sp.symbols(
                            f'theta_{key[0]}_{key[1]}_{key[2]}', real = True)
                    expo += li * lpj * theta_dict[key] * sp.I / 2
        expr = sp.exp(expo)

        # Compute the derivative sequence (Evaluate Hafnian)
        all_sbs = l_list + lp_list
        for sb, reps in reversed(list(zip(all_sbs, m_reps + n_reps))):
            for _ in range(reps):
                expr = expr.diff(sb)
            # evaluate the sb after all the derivatives are taken
            expr = expr.subs(sb, 0)

        # Evaluate all eta and theta symbols
        sub_dict = {}
        for key, val in eta_dict.items():
            order, fa, fb = key
            sub_dict[val] = eta(order, fa, fb)
        for key, val in theta_dict.items():
            order, fa, fb = key
            sub_dict[val] = theta(order, fa, fb)

        # Evaluate the eta and theta symbols
        val = expr.subs(sub_dict)
        return complex(val)
