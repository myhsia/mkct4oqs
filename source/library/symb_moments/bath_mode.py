# %%
from dataclasses import dataclass
from typing import List, Tuple, Callable


@dataclass(frozen = True, slots = True)
class BathMode:
    """Extended definition of the bath modes
        z_j equiv q_j if sig = 1
        z_j equiv p_j if sig = -1
    Extended definition of the bath modes:
        BathMode(sig, n) = ∑_j g_j Ω_j^n z_j(sig)
    where g_j characterizes the spectral density and Ω_j
    is the frequency of the j-th mode.
    """
    sig: int # signature = (1, -1), 1 for position, -1 for momentum
    n: int   # power of omega

    def __hash__(self):
        return hash((self.sig, self.n))

    def __str__(self):
        sig_str = "ρ" if self.sig == 1 else "π"
        return f"{sig_str}_{self.n}"


def BathModeCommute(
    mode1: BathMode,
    mode2: BathMode,
    theta_func: Callable[[int], complex],
    quantum: bool = True
) -> complex:
    if mode1.sig == mode2.sig or not quantum:
        return 0.0
    else:
        # \sum_j \sum_k g_j g_k \omega_j^n \omega_k^m [z_j, z_k]
        sign = 1.j if mode1.sig == 1 else -1.j
        n = mode1.n + mode2.n
        return sign * theta_func(n)


def apply_iLB(
        mode: BathMode,
        anharmon: float = 0.0,
        beta: float = 1.0
    ) -> List[Tuple[float, BathMode]]:
    """
    # apply i [H_B, BathMode(sig, n)] or {H_B, BathMode(sig, n)}
    Bath Liouvillian.
    - Harmonic (Quantum / Classical):
        Q_n -> P_{n+1}
        P_n -> -Q_{n+1}
    - Anharmonic approximation:
        P_n -> -Q_{n+1} - 3*a^2/beta Q_n
    """
    if mode.sig == 1:
        # q_n -> p_{n+1}
        result = [(+1.0, BathMode(sig = -1, n = mode.n+1))]
        return result
    else:
        result = [(-1.0, BathMode(sig = 1, n = mode.n+1))]
        if anharmon != 0.0:
            result.append(
                (-3.0 * anharmon ** 2 / beta, BathMode(sig = 1, n = mode.n)))
        return result
