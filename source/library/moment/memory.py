import mpmath as mp
from joblib import Memory


def memory_cache(J_mp, rescale, beta, expval_BathPoly,
                 quadratic: bool = False, cache_dir = "cache"):
    """
    Initializes joblib Memory in the specified cache_dir and returns
    folder-bound instances of `theta`, `eta`, and `expval_BathPoly_wrapper`.

    Weight families (``fam``) generalise the bath modes by an extra weight
    ``g_j``: family 0 is the bare weight (``g_j = 1``); family 1 is the
    quantum thermal weight ``g_j = coth(beta*omega_j/2)`` used by the
    anharmonic correction.  The pair kernels are

        theta(n, fa, fb) = (2/pi) ∫ dω J(ω) ω^n g^fa g^fb,
        eta(n, fa, fb)   = (2/pi) ∫ dω J(ω) ω^n g^fa g^fb <q_j^2>,

    with ``<q_j^2> = (1/2) coth(beta ω/2)`` (quantum) or ``1/(beta ω)``
    (classical).  ``fa = fb = 0`` reproduces the original kernels.
    """
    memory = Memory(location = cache_dir, verbose = 0)
    memory.clear(warn = False)
    dps = mp.mp.dps  # carry the precision into the (possibly joblib) workers
    def J_mp_rescaled(w):
        return J_mp(w) / rescale**2 if quadratic else J_mp(w)

    def g_w(w, fam: int):
        return 1.0 if fam == 0 else 1.0 / mp.tanh(beta * w / 2)

    @memory.cache
    def theta(n: int, fa: int = 0, fb: int = 0):
        def integrand(w):
            return 2 / mp.pi * J_mp_rescaled(w) * w**n * g_w(w, fa) * g_w(w, fb)

        with mp.workdps(dps):
            val_mp = mp.quad(integrand, [0, mp.inf])
        return float(val_mp)

    @memory.cache
    def eta(n: int, quantum: bool = True, fa: int = 0, fb: int = 0):
        def integrand(w):
            weight = g_w(w, fa) * g_w(w, fb)
            if quantum:
                return 1.0 / mp.pi * J_mp_rescaled(w) * w**n * weight / \
                    mp.tanh(beta * w / 2)
            else:
                return 2.0 / (mp.pi * beta) * J_mp_rescaled(w) * w**(n - 1) * weight

        with mp.workdps(dps):
            val_mp = mp.quad(integrand, [0, mp.inf])
        return float(val_mp)

    @memory.cache
    def expval_BathPoly_wrapper(bp_str: str, quantum: bool = True) -> complex:
        # Create lambda wrappers that bake in the current quantum flag
        _theta = lambda n, fa = 0, fb = 0: theta(n, fa, fb)
        _eta = lambda n, fa = 0, fb = 0: eta(n, quantum = quantum, fa = fa, fb = fb)
        return expval_BathPoly(bp_str, _theta, _eta, quantum = quantum)

    return theta, eta, expval_BathPoly_wrapper
