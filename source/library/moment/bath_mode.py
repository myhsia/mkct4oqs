# %%
from dataclasses import dataclass
from typing import List, Tuple, Callable


@dataclass(frozen = True, slots = True)
class BathMode:
    """Extended definition of the bath modes
        z_j equiv q_j if sig = 1
        z_j equiv p_j if sig = -1
    Extended definition of the bath modes:
        BathMode(sig, n, fam) = ∑_j g_j Ω_j^n w_j^fam z_j(sig)
    where g_j characterizes the spectral density, Ω_j is the frequency of
    the j-th mode, and ``w_j`` is an optional weight belonging to a "family"
    (``fam``): family 0 is the bare weight (w_j = 1); family ``f`` carries
    ``w_j^f`` with ``w_j = coth(beta*Ω_j/2)``, used by the Gaussian closure
    of the quartic bath, whose index counts the anharmonic vertices.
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

    The anharmonic branch is the **Gaussian (Hartree / self-consistent
    harmonic) closure** of the quartic bath, not Wick's theorem: the cubic
    residual is linearised as ``q_j^3 -> 3 <q_j^2> q_j``, which makes
    ``H_B`` effectively quadratic,

        H_eff = sum_j w_j/2 (p_j^2 + kappa_j q_j^2),
        kappa_j = 1 + 3 a^2 <q_j^2>,

    so that ``i L_B`` is the derivation ``i[H_eff, .]``:

        [H_eff, q] = 0         ->  Q^(f)_n -> +P^(f)_{n+1}
        [H_eff, p] != 0        ->  P^(f)_n -> -Q^(f)_{n+1}
                                             - (3 a^2 / 2) Q^(f+1)_{n+1}

    (quantum), and ``P^(f)_n -> -Q^(f)_{n+1} - (3a^2/beta) Q^(f)_n``
    (classical).  Every term is linear in the modes, so the action is a
    derivation and the weight family **must be carried through**: a family
    ``f`` mode carries ``w_j^f`` with ``w_j = coth(beta*w_j/2)``, and the
    anharmonic branch multiplies one further variance ``<q_j^2> = w_j/2``,
    hence ``f -> f+1``.  The family index therefore counts the anharmonic
    vertices of the term; dropping it (the behaviour before 2026-12-08)
    silently
    evolved a weighted mode as an unweighted one and changed the moments from
    the fifth order on.

    The classical closure multiplies by ``1/(beta*w_j)``, not by a power of
    ``coth``, so it keeps its family -- correct because the classical branch
    never leaves family 0 (only the quantum branch raises it).
    """
    if mode.sig == 1:
        # i[H_eff, q_j] = w_j p_j for any function of q_j: there is no
        # anharmonic branch on a coordinate mode, whatever its family.
        result = [(+1.0, BathMode(sig = -1, n = mode.n+1, fam = mode.fam))]
        return result
    else:
        result = [(-1.0, BathMode(sig = 1, n = mode.n+1, fam = mode.fam))]
        if anharmon != 0.0:
            if quantum:
                result.append(
                    (-1.5 * anharmon ** 2,
                     BathMode(sig = 1, n = mode.n + 1, fam = mode.fam + 1)))
            else:
                result.append(
                    (-3.0 * anharmon ** 2 / beta,
                     BathMode(sig = 1, n = mode.n, fam = mode.fam)))
        return result
