# %%
"""The moment sequence in the frequency variable: the class correction.

Sign and variable convention
----------------------------
``moments.py`` archives ``Omega_n = <<L**n A, A>> / <<A, A>>`` with ``L`` the
anti-Hermitian Liouvillian, so the sequence alternates parity::

    Omega_n = i**n R_n ,   R_n real

(measured on the archives: ``max|Im R_n| / max|R_n| = 0``).  The spectral measure
therefore lives on the **real frequency axis**, and the resolvent is a Stieltjes
transform taken in ``z = i s``::

    K(s) = i F(i s) ,    F(z) = int dmu(omega) / (z + omega) ,   mu >= 0 ,

whose moments are ``nu_n = (-i)**n Omega_n``.

Why this module exists
----------------------
``library/mkct_cdfit/diagnose.py``'s finding 7 once judged the sequence by
``numpy.linalg.eigvalsh`` of the Hankel matrix of ``Omega_n`` and concluded it was not
Stieltjes, so that the continued fraction was closed permanently.  That matrix is
complex *symmetric* (``||H - H^T|| = 0``) and ``eigvalsh`` reads one triangle as if it
were Hermitian, so its "negative eigenvalues" were not spectral facts about the
sequence.  Rotated into the frequency variable the same Hankel is Hermitian positive
semidefinite (measured ``min eig -3e-17`` relative, ``0/13`` negative) and every
``beta_n`` is real and positive at 60 digits, in both projections.

Those functions are therefore **kept**: they are the evidence for the correction, and
without them the manuscript would carry the false verdict again.  The continued
fraction *as a solver*, the terminator and the vector recursion were rejected on
measurement and their code is gone; their numbers and mechanisms are in
``REJECTED.md`` at the repository root.

Everything here works on the **stored** moments, i.e. in the rescaled time/frequency
the solver uses (``Omega_n = rescale**n Omega_n_phys``); a positive scaling of a moment
sequence is again a moment sequence, so no rescaling is needed.

The module prints nothing and writes nothing.
"""
# %%
import numpy as np
from numpy.typing import NDArray

from mkct_cdfit.recurrence import jacobi_coeffs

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

    A positive-definite moment functional has every ``beta_n > 0``; a negative,
    complex or vanishing one means the archived precision has run out (or the
    convention is wrong).  The count is the evidence for the class and the measure of
    how far the archived precision carries the recurrence.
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
    :mod:`mkct_cdfit.recurrence` carries the Stieltjes/Gautschi recurrence and the
    growth rescaling the spin-boson sequences need; it is the one implementation and
    this wrapper only exists to state the convention.
    """
    return jacobi_coeffs(nu, int(levels), precise = precise, dps = dps)


def gauss_rule(
    alpha: NDArray[np.complex128],
    beta: NDArray[np.complex128],
    levels: int,
) -> tuple:
    """Nodes and weights of the ``levels``-point Gauss rule of the measure.

    The rule's nodes are the spectral points of the moment sequence: they come out
    **real** for a positive sequence, which is the statement that the poles of the
    fraction sit on ``s = i*node``, i.e. on the imaginary axis.  Weights sum to one.
    """
    diag = np.real(np.asarray(alpha)[:levels])
    off = np.real(np.asarray(beta)[1:levels])
    mat = np.diag(diag)
    if levels > 1:
        root = np.sqrt(np.abs(off))
        mat += np.diag(root, 1) + np.diag(root, -1)
    nodes, vecs = np.linalg.eigh(mat)
    return nodes, vecs[0, :] ** 2

# %%
