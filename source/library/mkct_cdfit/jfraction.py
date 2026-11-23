# %%
"""The memory kernel as a Jacobi continued fraction, built in the frequency variable.

Sign and variable convention
----------------------------
``moments.py`` archives ``Omega_n = <<L**n A, A>> / <<A, A>>`` with ``L`` the
anti-Hermitian Liouvillian, so the sequence alternates parity::

    Omega_n = i**n R_n ,   R_n real

(measured on the archives: ``max|Im R_n| / max|R_n| = 0``).  The spectral
measure therefore lives on the **real frequency axis**, and the resolvent is a
Stieltjes transform taken in ``z = i s``::

    K(s) = i F(i s) ,    F(z) = int dmu(omega) / (z + omega) ,   mu >= 0 ,

whose moments are ``nu_n = (-i)**n Omega_n``.  A fraction built from ``Omega_n``
in ``s`` is a *complex* Jacobi fraction and owes no positivity; the one built
from ``nu_n`` in ``z`` is the classical J-fraction, whose ``beta_n`` are positive
and whose every truncation is class-preserving.  This module builds the latter.

The correlation is the level-0 fraction and the kernel is the level-1 one:
Mori's recursion gives ``K~(s) = -beta_1 C~_1(s)`` in the frequency variable, so
the kernel's ``L``-point Gauss rule is the rule of the tridiagonal with level 0
removed, weighted by ``-beta_1``.  The sign is fixed by the hierarchy's own
initial condition, ``K(0) = Omega_2 - Omega_1**2 = -beta_1`` (checked on the
archives to ``4e-15``), and it is the opposite of the correlation's mass of one.

Why the variable matters
------------------------
``library/mkct_cdfit/diagnose.py``'s finding 7 judged the sequence by
``numpy.linalg.eigvalsh`` of the Hankel matrix of ``Omega_n``.  That matrix is
complex *symmetric* (``||H - H^T|| = 0``) and ``eigvalsh`` reads one triangle as
if it were Hermitian, so its "negative eigenvalues" are not spectral facts about
the sequence.  Rotated into the frequency variable the same Hankel is Hermitian
positive semidefinite (measured: ``min eig -3e-17`` relative, ``0/13``
negative), and every ``beta_n`` is real and positive.  :func:`hankel_eigenvalues`
therefore *refuses* a matrix that is not Hermitian, which keeps the wrong test
from coming back.

Everything works on the **stored** moments, i.e. in the rescaled time/frequency
the solver uses (``Omega_n = rescale**n Omega_n_phys``).  A positive scaling of a
moment sequence is again a moment sequence, so no rescaling is needed here; the
nodes come out in the stored frequency, and the kernel is the stored one.

The module prints nothing and writes nothing.
"""
# %%
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mkct_cayley import jacobi_coeffs

#: Relative tolerance on the rotation and on the coefficients' reality.
REAL_TOL = 1e-10


# %% ------------------------------------------------------- the moment sequence
def frequency_moments(mom: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """``nu_n = (-i)**n Omega_n`` with ``nu_0 = 1``, from the stored moments.

    ``mom`` holds ``Omega_1 .. Omega_N`` (the archive's convention: order 0 is
    implied), of shape ``(N,)`` or ``(N, d, d)``.  Returns ``(N+1, ...)``.
    """
    om = np.asarray(mom, dtype = np.complex128)
    power = np.arange(om.shape[0] + 1).reshape((-1,) + (1,) * (om.ndim - 1))
    unit = np.ones((1,) + om.shape[1:], dtype = np.complex128)
    return (-1j) ** power * np.concatenate((unit, om))


def real_defect(nu: NDArray[np.complex128]) -> float:
    """``max|Im nu| / max|nu|``: zero when the rotation convention is right."""
    nu = np.asarray(nu)
    scale = float(np.abs(nu).max())
    return 0.0 if scale == 0 else float(np.abs(nu.imag).max() / scale)


def moment_hankel(
    seq: NDArray[np.complex128],
    half: int = None,
) -> NDArray[np.complex128]:
    """The Hankel matrix ``H_ij = seq[i + j]`` of a scalar or block sequence."""
    seq = np.asarray(seq, dtype = np.complex128)
    size = (seq.shape[0] // 2) if half is None else int(half)
    blocks = seq[:2 * size]
    if seq.ndim == 1:
        return np.array([[blocks[i + j] for j in range(size)] for i in range(size)])
    return np.block([[blocks[i + j] for j in range(size)] for i in range(size)])


def hankel_eigenvalues(
    seq: NDArray[np.complex128],
    half: int = None,
    tol: float = REAL_TOL,
) -> NDArray[np.float64]:
    """Eigenvalues of the moment Hankel, refusing a non-Hermitian matrix.

    ``H_ij = seq[i + j]``.  The unrotated sequence gives a complex-symmetric
    ``H``; that is not a Hermitian matrix and a Hermitian-only routine would
    silently read one triangle, so this raises instead of answering.  A positive
    measure has ``H >= 0``; the returned values are normalised by ``max|H|``.
    """
    mat = moment_hankel(seq, half)
    scale = float(np.abs(mat).max())
    mat = mat / scale if scale else mat
    defect = float(np.abs(mat - mat.conj().T).max())
    if defect > tol:
        raise ValueError(
            "the moment Hankel is not Hermitian "
            f"(||H - H^dag|| / max|H| = {defect:.3e}); rotate the sequence into "
            "the frequency variable with frequency_moments() before asking for "
            "a Hermitian spectrum")
    return np.linalg.eigvalsh(mat)


# %% ---------------------------------------------------------- the coefficients
def usable_levels(
    alpha: NDArray[np.complex128],
    beta: NDArray[np.complex128],
    tol: float = REAL_TOL,
) -> int:
    """Consecutive levels whose ``alpha``/``beta`` are real and ``beta > 0``.

    The truncation that keeps the class is the one cut at a positive real
    ``beta``; a negative, complex or vanishing one means the archived precision
    has run out (or the convention is wrong), and every deeper level is
    meaningless.
    """
    n = 0
    for a, b in zip(np.asarray(alpha)[1:], np.asarray(beta)[1:]):
        if abs(b.imag) > tol * abs(b) or b.real <= 0:
            break
        if abs(a.imag) > tol * max(abs(a), 1.0):
            break
        n += 1
    return n


def coefficients(
    nu: NDArray[np.complex128],
    levels: int,
    precise: bool = True,
    dps: int = 50,
):
    """``(alpha, beta, norms)`` of the J-fraction of ``nu`` (delegates).

    ``levels`` counts coefficient pairs, so ``2 * levels`` moments are read.
    ``mkct_cayley.jacobi_coeffs`` carries the Stieltjes/Gautschi recurrence and
    the growth rescaling the spin-boson sequences need; it is the one
    implementation and this wrapper only exists to state the convention.
    """
    return jacobi_coeffs(nu, int(levels), precise = precise, dps = dps)


def gauss_rule(
    alpha: NDArray[np.complex128],
    beta: NDArray[np.complex128],
    levels: int,
    drop: int = 0,
    weight: float = 1.0,
) -> tuple:
    """Nodes and weights of the ``levels``-point Gauss rule of the fraction.

    The rule starting at level 0 is the ``levels``-point Gauss quadrature of the
    measure ``mu`` (weights sum to 1); ``drop = 1`` is the kernel's own fraction,
    and the caller passes ``weight = beta[1]``.  Needs ``levels + drop``
    coefficient pairs.  Returns real ``(nodes, weights)``.
    """
    stop = drop + int(levels)
    diag = np.real(np.asarray(alpha)[drop:stop])
    off = np.real(np.asarray(beta)[drop + 1:stop])
    mat = np.diag(diag)
    if levels > 1:
        root = np.sqrt(np.abs(off))
        mat += np.diag(root, 1) + np.diag(root, -1)
    nodes, vecs = np.linalg.eigh(mat)
    return nodes, weight * vecs[0, :] ** 2


def evaluate(
    tau: NDArray[np.float64],
    nodes: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """``sum_k w_k exp(+i node_k tau)``, the Gauss reconstruction of the kernel.

    The sign is ``+i``: ``C(t) = int dmu(omega) exp(i omega t)`` follows from the
    moment definition, so the Taylor coefficients of this sum are
    ``nu_n / n! = Omega_n / n!`` and not ``Omega_n``.  The matrix case carries
    ``nodes``/``weights`` of shape ``(d, d, levels)`` and returns ``(nt, d, d)``.
    """
    tau = np.asarray(tau, dtype = np.float64)
    nodes = np.asarray(nodes, dtype = np.float64)
    weights = np.asarray(weights, dtype = np.float64)
    if nodes.ndim == 1:
        return np.exp(1j * np.outer(tau, nodes)) @ weights.astype(np.complex128)
    phase = np.exp(1j * tau[:, None, None, None] * nodes[None])
    return np.einsum("tijk,ijk->tij", phase, weights.astype(np.complex128))


def lanczos_coefficients(
    M,
    b: NDArray[np.complex128],
    ell: NDArray[np.complex128],
    levels: int,
):
    """``alpha, beta`` of the J-fraction built on the **vectors**, not the moments.

    The two-sided (bi-orthogonal) Lanczos recursion: one Krylov sequence
    ``w_n = p_n(M) b`` and its dual ``u_n = p_n(M^T) ell``, so
    ``u_n . w_n = L(p_n**2)`` is the norm the moment route gets from a Hankel
    determinant.  Two products per level and no Hankel solve: the conditioning is
    that of the Krylov space instead of that of the moment matrix, which is the
    wall :func:`coefficients` hits.  ``M`` is a square matrix (sparse or dense),
    the **Hermitian** generator, i.e. ``-i`` times the anti-Hermitian one; the
    transpose in the dual sequence is what keeps the recursion exact when ``M`` is
    complex, and it coincides with ``M`` only for a real generator.

    ``L(x**n) = ell . (M**n b)`` with the plain bilinear pairing (no conjugation),
    and ``ell . b`` must be non-zero.  Returns ``(alpha, beta)`` laid out as
    :func:`coefficients` does: ``alpha[0..levels-1]`` and ``beta[0..levels]`` with
    ``beta[0]`` the mass.
    """
    w_prev = np.zeros_like(b)
    w = np.asarray(b, dtype = np.complex128).copy()
    u_prev = np.zeros_like(b)
    u = np.asarray(ell, dtype = np.complex128).copy()
    mass = complex(np.dot(u, w))
    if mass == 0:
        raise ValueError("the moment functional vanishes on the initial vector")
    alpha, beta = [], [mass]
    den = mass
    for _ in range(int(levels)):
        prod = M @ w
        a_n = complex(np.dot(u, prod)) / den
        w_next = prod - a_n * w - beta[-1] * w_prev
        u_next = M.T @ u - a_n * u - beta[-1] * u_prev
        alpha.append(a_n)
        w_prev, w = w, w_next
        u_prev, u = u, u_next
        num = complex(np.dot(u, w))
        beta.append(num / den)
        den = num
        if den == 0:
            break
    return np.array(alpha), np.array(beta)


# %% --------------------------------------------------------------- the terminator
def terminator_ladder(
    alpha: NDArray[np.complex128],
    beta: NDArray[np.complex128],
    levels: int,
    model: str = "sqrt",
    big: int = 600,
) -> tuple:
    """``alpha``/``beta`` extended past ``levels`` by a tail model.

    ``"sqrt"`` takes the tail constant, ``alpha_n = alpha_L`` and
    ``beta_n = beta_L``: the infinite fraction of a constant ladder has a
    **square-root branch point** instead of poles, so the tail carries a cut and
    the spectral density is continuous --- which is the only way a truncated
    fraction can decay in time.  ``"quad"`` takes ``beta_n = c (n - L + 1)**2``
    with ``c`` fitted from ``beta_L``, the exponential-band tail.  Both read their
    parameters from the last measured coefficients, so the depth stays the single
    knob.  ``big`` is where the extended ladder is cut: a few hundred levels make
    the cut smooth on a grid, and the exact square-root tail is the ``big -> inf``
    limit of that truncation.
    """
    a = list(np.real(np.asarray(alpha)[:levels]))
    b = list(np.real(np.asarray(beta)[:levels + 1]))
    if len(a) < 1:
        raise ValueError("at least one level is needed")
    a_inf = a[-1]
    if model == "sqrt":
        b_inf = b[-1]
        while len(a) < big:
            a.append(a_inf)
            b.append(b_inf)
    elif model == "quad":
        c = (b[-1] / (len(a) - 1) ** 2) if len(a) > 1 else 0.0
        while len(a) < big:
            a.append(a_inf)
            b.append(c * (len(a) - levels + 1) ** 2)
    else:
        raise ValueError(f"unknown tail model {model!r}; use 'sqrt' or 'quad'.")
    return np.array(a), np.array(b[:len(a)])


def spectral_density(
    alpha: NDArray[np.complex128],
    beta: NDArray[np.complex128],
    omega: NDArray[np.float64],
    eta: float,
    levels: int = None,
    model: str = "sqrt",
    big: int = 600,
) -> NDArray[np.float64]:
    """``rho(omega) = -Im F(omega + i eta) / pi`` of the terminated fraction.

    ``F`` is the fraction of :func:`coefficients`, which satisfies
    ``int d rho(w) / (z - w)``, so ``rho >= 0`` and ``int rho = beta_0`` for a
    positive sequence; both are the checks the caller should apply.  ``eta`` is the
    width that regularises the cut --- the terminated fraction has no poles past
    level ``levels - 1``, so the cut is the only source of ``Im F`` there, and it is
    what makes the curve decay in time.  The density is the object that replaces
    the finite Gauss rule, and the time-domain curve is its quadrature,
    ``mkct_cdfit.jfraction.evaluate(t, omega, rho * domega)``.
    """
    lv = int(alpha.size) if levels is None else int(levels)
    a, b = terminator_ladder(alpha, beta, lv, model = model, big = big)
    z = np.asarray(omega, dtype = np.float64) + 1j * float(eta)
    f = np.zeros_like(z, dtype = np.complex128)
    for n in range(a.size - 1, -1, -1):
        f = b[n] / (z - a[n] - f)
    return -f.imag / np.pi


# %% ------------------------------------------------------------------- the object
@dataclass
class JFrac:
    """The kernel as a family of Gauss rules, one per matrix element.

    ``nodes``/``weights`` have shape ``(d, d, levels)`` and are real; ``levels``
    is the number of quadrature points actually used, ``state`` carries the
    witnesses (the per-element usable count, the nodes, the growth verdict).
    ``__call__`` evaluates on the **stored** (rescaled) time axis and returns
    ``(nt, d, d)`` -- the same contract ``mkct_cdfit.solver.CDFConvolution``
    expects, so the march and its metric are identical to the fitted family's --
    or ``(nt,)`` when the sequence was a scalar one (``scalar``).
    """

    nodes: NDArray[np.float64]
    weights: NDArray[np.float64]
    levels: int
    state: dict = field(default_factory = dict)
    scalar: bool = False

    @property
    def degree(self) -> int:
        return int(self.levels)

    def __call__(self, tau: NDArray[np.float64]) -> NDArray[np.complex128]:
        out = evaluate(tau, self.nodes, self.weights)
        return out[:, 0, 0] if self.scalar else out


def jf_from_moments(
    mom: NDArray[np.complex128],
    levels: int = None,
    kernel: bool = True,
    precise: bool = True,
    dps: int = 50,
) -> "JFrac":
    """Build the J-fraction of the stored moments, one element at a time.

    ``kernel`` selects the kernel's fraction (level 0 dropped, mass ``-beta_1``);
    ``False`` gives the correlation's own fraction (mass one), which is the
    object the published article compares in the time and frequency domains.
    ``levels`` defaults to the deepest rule the moments support and is capped by
    the per-element :func:`usable_levels`.  An element whose sequence cannot
    supply a level is recorded with one node and flagged in ``state``: a
    cross-correlation is not an autocorrelation, so its sequence carries no
    positive measure, and only the matrix-valued (block) fraction can serve it.
    """
    om = np.asarray(mom, dtype = np.complex128)
    nu = frequency_moments(om)
    if om.ndim == 1:
        stack = nu[:, None, None]
    else:
        stack = nu
    d0, d1 = stack.shape[1], stack.shape[2]
    deepest = (om.shape[0] - 1) // 2 if kernel else om.shape[0] // 2
    want = deepest if levels is None else int(levels)
    want = max(1, min(want, deepest))

    nodes = np.zeros((d0, d1, want))
    weights = np.zeros((d0, d1, want))
    used = np.zeros((d0, d1), dtype = int)
    for i in range(d0):
        for j in range(d1):
            seq = stack[:, i, j]
            if not np.any(seq[1:]):
                continue
            alpha, beta, _ = coefficients(seq, want + int(kernel),
                                          precise = precise, dps = dps)
            n_use = min(want - 1, usable_levels(alpha, beta))
            if n_use < 1:
                used[i, j] = -1
                continue
            mass = -float(np.real(beta[1])) if kernel else 1.0
            x, w = gauss_rule(alpha, beta, n_use, drop = 1 if kernel else 0,
                              weight = mass)
            nodes[i, j, :n_use] = x
            weights[i, j, :n_use] = w
            used[i, j] = n_use
    state = {
        "n_mom": int(om.shape[0]),
        "kernel": bool(kernel),
        "levels_requested": int(want),
        "levels_used": int(used[used > 0].max()) if np.any(used > 0) else 0,
        "levels_per_element": used.tolist(),
        "real_defect": real_defect(nu),
    }
    return JFrac(nodes = nodes, weights = weights,
                 levels = int(used[used > 0].max()) if np.any(used > 0) else 0,
                 state = state, scalar = om.ndim == 1)

# %%
