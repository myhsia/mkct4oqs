# %%
"""The ``Y``-basis engine for the quartic (anharmonic) bath.

Modules
-------
``algebra``   the exact ``Y_m^{a,b}`` action of ``iL_0`` and ``iL_1``, and the
              collapse ``[x, .]`` that turns two sums into one;
``table``     single-oscillator moment tables and their ``J``-integrated
              kernels, with the normal ordering :func:`merge`;
``string``    ordered bath strings, their Liouvillian action and the continuum
              pairing rule that averages them;
``moments``   :func:`y_moments`, the entry point the driver calls.

Why it exists: the quartic bath cannot be written in the linear-mode string
basis (its vertex is a *sum* of fourth powers), so the previous treatment
linearised it.  In the ``Y`` basis each term carries exactly one coupling
constant and the algebra closes, so the bath is exact in ``lam``, and the
continuum average needs no unknown ``sum_k c_k f(w_k)``: an odd coupling power
has no continuum limit and every surviving term carries ``c^2``
(``REJECTED.md`` section 22).
"""
from moment.yterm.moments import y_moments

__all__ = ["y_moments"]
