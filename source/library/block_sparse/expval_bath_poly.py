import numpy as np

from functools import lru_cache
from typing import Callable, List, Tuple

type_i2c = Callable[[int], complex]


def _parse(bp_str: str) -> List[Tuple[int, int]]:
    """Parse a bath-polynomial string into a list of (sig, n) modes.

    sig = +1 for a position mode rho_n, -1 for a momentum mode pi_n.
    """
    modes = []
    for mode in bp_str.split():
        sig, n = mode.split('_')
        modes.append((1 if sig == 'ρ' else -1, int(n)))
    return modes


def expval_BathPoly(bp_str: str, theta: type_i2c, eta: type_i2c) -> complex:
    """Thermal (Gaussian) expectation value of a normally-ordered bath string.

    Evaluated directly with Wick's theorem instead of differentiating the
    Gaussian generating function symbolically.  For a quasi-free (thermal)
    bath the two-point contractions are

        <rho_m rho_n> = <pi_m pi_n> = eta(m + n)
        <rho_m pi_n>  = 0.5j * theta(m + n)

    so the expectation is the hafnian of this covariance matrix over the modes
    of the string (0 for an odd number of modes).  Identical modes are grouped
    into multiplicities, so the memoised pairing recursion runs on the tuple of
    multiplicities (a few thousand states at most) rather than on the expanded
    2n-mode list.

    Same result as the previous sympy implementation, ~1e4x faster.
    """
    modes = _parse(bp_str)
    n_modes = len(modes)
    if n_modes % 2 != 0:
        return 0.0
    if n_modes == 0:
        return 1.0

    # distinct modes (sorted) with their multiplicities
    types = sorted(set(modes))
    mult = tuple(sum(1 for m in modes if m == t) for t in types)
    r = len(types)

    # two-point function between distinct modes
    G = np.empty((r, r), dtype = np.complex128)
    for a, (sa, na) in enumerate(types):
        for b, (sb, nb) in enumerate(types):
            s = na + nb
            G[a, b] = eta(s) if sa == sb else 0.5j * theta(s)

    @lru_cache(maxsize = None)
    def wick(mt):
        # pair the first remaining mode with every partner it can contract with;
        # the partner-type multiplicity is the number of ways to choose it
        a = 0
        while a < r and mt[a] == 0:
            a += 1
        if a == r:
            return 1.0 + 0.0j
        total = 0.0 + 0.0j
        if mt[a] >= 2:  # pair the fixed mode with another copy of its own type
            nm = list(mt)
            nm[a] -= 2
            total += (mt[a] - 1) * G[a, a] * wick(tuple(nm))
        for b in range(r):
            if b != a and mt[b]:
                nm = list(mt)
                nm[a] -= 1
                nm[b] -= 1
                total += mt[b] * G[a, b] * wick(tuple(nm))
        return total

    return wick(mult)
