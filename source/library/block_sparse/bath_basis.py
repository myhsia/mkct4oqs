import numpy as np

from block_sparse.bath_mode import BathMode
from block_sparse.bath_polynomial import BathPolynomial
from block_sparse.apply_iLv_blocks import Key, poly_key, apply_iLv_structured

from typing import Dict, List, Optional, Tuple


EMPTY_KEY: Key = ((), ())


def key_order(key: Key) -> int:
    return len(key[0]) + len(key[1])


def key_max_power(key: Key) -> int:
    powers = [n for (n, _fam) in list(key[0]) + list(key[1])]
    if len(powers) == 0:
        return 0
    return max(powers)


def key_to_poly(key: Key) -> BathPolynomial:
    pos_modes = [BathMode(sig = 1, n = n, fam = fam) for (n, fam) in key[0]]
    mom_modes = [BathMode(sig = -1, n = n, fam = fam) for (n, fam) in key[1]]
    return BathPolynomial(coeff = 1.0, pos_modes = pos_modes, mom_modes = mom_modes)


def _mode_str(sig_str: str, n: int, fam: int) -> str:
    base = f"{sig_str}_{n}"
    return base if fam == 0 else f"{base}:{fam}"


def key_to_str(key: Key) -> str:
    # identical format to BathPolynomial._str_poly() (fam suffix for fam != 0)
    parts = [_mode_str("ρ", n, fam) for (n, fam) in key[0]]
    parts += [_mode_str("π", n, fam) for (n, fam) in key[1]]
    return " ".join(parts)


class BathStringBasis:
    """Block index set for the block-sparse Liouvillian.

    The basis is built either by a depth-limited BFS (moments mode, used by
    the block_moments_* drivers: starting from the empty string, all normally
    ordered bath strings reachable from up to `Nmax` structured applications
    of iLv are enumerated, subject to total order <= K_max; sufficient for
    moments Omega_n with n <= min(Nmax, ...)) or, with closure=True, to a
    fixed point under apply_fn restricted to order <= K_max (propagation
    mode: the exact reachable set of the truncated hierarchy, realizing the
    compressed generator Pi_K L Pi_K; needed for dynamics because low-order
    strings can require long paths from the vacuum).
    Mode powers are then automatically <= Nmax (they grow by at most one per
    application), so no separate power cap is needed.
    """

    def __init__(
        self,
        K_max: int,
        Nmax: int,
        poly_coeffs: List[complex] = None,
        theta_func = None,
        apply_fn = None,
        closure: bool = False,
        pbar = None,
    ):
        self.K_max = K_max
        self.Nmax = Nmax
        self.keys: List[Key] = [EMPTY_KEY]
        self.index: Dict[Key, int] = {EMPTY_KEY: 0}
        self.first_order_reached: Dict[Key, int] = {EMPTY_KEY: 0}

        if apply_fn is None:
            def apply_fn(key: Key):
                poly = key_to_poly(key)
                return apply_iLv_structured(poly, poly_coeffs, theta_func)

        if closure:
            # Full reachable set with order <= K_max and letter <= Nmax:
            # iterate apply_fn to a fixed point. This realizes the
            # projector-compressed generator Pi L Pi on that set, the right
            # truncation for PROPAGATION: low-order strings can require long
            # paths from the vacuum (mid-order strings like rho_0 pi_0^5 are
            # only reached through excursions to higher intermediate levels),
            # so a level-capped BFS misses them and leaks their Wick-paired
            # couplings. The letter cap Nmax truncates the chain itself
            # (Nakajima-Zwanzig memory depth); Gauss exactness keeps all
            # retained coefficients exact. For the chain basis Nmax <=
            # bath.Nc is structural; for monomials it must be set (labels
            # alone are unreachable above ~level count, so closure without a
            # letter cap would not terminate).
            frontier = [EMPTY_KEY]
            level = 0
            while frontier:
                level += 1
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(strings = len(self.keys))
                next_frontier = []
                for key in frontier:
                    out = apply_fn(key)
                    for (akey, _, _) in out.keys():
                        if akey in self.index:
                            continue
                        if key_order(akey) > self.K_max:
                            continue
                        if key_max_power(akey) > self.Nmax:
                            continue
                        self.index[akey] = len(self.keys)
                        self.keys.append(akey)
                        self.first_order_reached[akey] = level
                        next_frontier.append(akey)
                frontier = next_frontier
            self.max_first_level = level
        else:
            frontier = [EMPTY_KEY]
            for level in range(Nmax):
                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(strings = len(self.keys))
                next_frontier = []
                for key in frontier:
                    out = apply_fn(key)
                    for (akey, _, _) in out.keys():
                        if akey in self.index:
                            continue
                        if key_order(akey) > self.K_max:
                            continue
                        self.index[akey] = len(self.keys)
                        self.keys.append(akey)
                        self.first_order_reached[akey] = level + 1
                        next_frontier.append(akey)
                frontier = next_frontier

        self.order = np.array([key_order(k) for k in self.keys], dtype = int)

    def index_of(self, key: Key, default = None):
        idx = self.index.get(key, None)
        if idx is None:
            if default is None:
                raise KeyError(f"Bath string not in basis: {key_to_str(key)}")
            return default
        return idx

    def __len__(self):
        return len(self.keys)

    def __str__(self):
        lines = [
            f"BathStringBasis: {len(self)} strings, "
            f"K_max = {self.K_max}, Nmax = {self.Nmax}"
        ]
        for i, key in enumerate(self.keys):
            lines.append(f"{i:8d}  {key_order(key):3d}  {key_to_str(key)}")
        return "\n".join(lines)
