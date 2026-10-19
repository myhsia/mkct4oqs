# %%
from dataclasses import dataclass
from typing import List, Tuple, Callable


@dataclass(frozen = True, slots = True)
class BathMode:
    """Extended definition of the bath modes
        z_j equiv q_j if sig = 1
        z_j equiv p_j if sig = -1
    Extended definition of the bath modes:
        BathMode(sig, n, fam) = ∑_j g_j Ω_j^n w_j z_j(sig)
    where g_j characterizes the spectral density, Ω_j is the frequency of
    the j-th mode, and ``w_j`` is an optional weight belonging to a "family"
    (``fam``): family 0 is the bare weight (w_j = 1); family 1 is the quantum
    thermal weight w_j = coth(beta*Ω_j/2), used by the anharmonic correction.
    """
    sig: int      # signature = (1, -1), 1 for position, -1 for momentum
    n: int        # power of omega
    fam: int = 0  # weight family (0 = bare)

    def __hash__(self):
        return hash((self.sig, self.n, self.fam))

    def __str__(self):
        sig_str = "ρ" if self.sig == 1 else "π"
        base = f"{sig_str}_{self.n}"
        return base if self.fam == 0 else f"{base}:{self.fam}"


def BathModeCommute(
    mode1: BathMode,
    mode2: BathMode,
    theta_func: Callable[..., complex],
    quantum: bool = True
) -> complex:
    if mode1.sig == mode2.sig or not quantum:
        return 0.0
    else:
        # \sum_j \sum_k g_j g_k \omega_j^n \omega_k^m w_j w_k [z_j, z_k]
        sign = 1.j if mode1.sig == 1 else -1.j
        n = mode1.n + mode2.n
        return sign * theta_func(n, mode1.fam, mode2.fam)


def apply_iLB(
        mode: BathMode,
        anharmon: float = 0.0,
        beta: float = 1.0,
        quantum: bool = True
    ) -> List[Tuple[float, BathMode]]:
    """
    # apply i [H_B, BathMode(sig, n)] or {H_B, BathMode(sig, n)}
    Bath Liouvillian.
    - Harmonic (Quantum / Classical):
        Q_n -> P_{n+1}
        P_n -> -Q_{n+1}
    - Anharmonic (thermal-variance linearisation of -a^2 ∑_j c_j ω_j^{n+1} q_j^3):
        P_n -> -Q_{n+1} - (3 a^2 / 2) R_{n+1},
        R_{n+1} = ∑_j c_j ω_j^{n+1} coth(βω_j/2) q_j
        (quantum; family 1),  and  -3 a^2 / beta Q_n  (classical; family 0).
    """
    if mode.sig == 1:
        # q_n -> p_{n+1}
        result = [(+1.0, BathMode(sig = -1, n = mode.n+1))]
        return result
    else:
        result = [(-1.0, BathMode(sig = 1, n = mode.n+1))]
        if anharmon != 0.0:
            if quantum:
                result.append(
                    (-1.5 * anharmon ** 2,
                     BathMode(sig = 1, n = mode.n + 1, fam = 1)))
            else:
                result.append(
                    (-3.0 * anharmon ** 2 / beta,
                     BathMode(sig = 1, n = mode.n)))
        return result
