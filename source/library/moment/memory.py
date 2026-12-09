# %%
"""Bath kernels and the BathPolynomial expectation values, disk-cached.

``theta``, ``eta`` and the expectation value of a bath polynomial are
expensive, so they are memoised with ``joblib.Memory``.  The memoised bodies
are **module-level functions taking plain numbers**: a closure would be
persisted together with every new cache entry, and in a frozen bundle that
costs about 0.6 s per entry (measured on the cluster), which turns a long run
into a cache-writing benchmark.  With plain arguments the store is a few
milliseconds and the cached functions stay picklable by reference.

Weight families (``fam``) generalise the bath modes by an extra weight
``g_j``: family 0 is the bare weight (``g_j = 1``); family ``f`` carries
``g_j^f`` with ``g_j = coth(beta*omega_j/2)``, the thermal-variance weight of
the Gaussian (Hartree) closure of the quartic bath, whose index counts the
anharmonic vertices.  The pair kernels are

    theta(n, fa, fb) = (2/pi) ∫ dω J(ω) ω^n g^fa g^fb,
    eta(n, fa, fb)   = (2/pi) ∫ dω J(ω) ω^n g^fa g^fb <q_j^2>,

with ``<q_j^2> = (1/2) coth(beta ω/2)`` (quantum) or ``1/(beta ω)``
(classical).  ``fa = fb = 0`` reproduces the original kernels.  Both converge
in the infrared only while ``fa + fb < n + 2`` (theta) or ``< n + 1`` (eta);
the hierarchy respects that bound with a wide margin (the reachable family is
about ``n/2``), so no moment touches a divergent kernel.
"""
import functools

import mpmath as mp
from joblib import Memory

from qutils import ohmic_J

_MEMS = {}          # cache_dir -> Memory (one backend per directory)
_EXPVAL = {}        # engine name -> expectation-value function


def _memory(cache_dir):
    mem = _MEMS.get(cache_dir)
    if mem is None:
        mem = _MEMS[cache_dir] = Memory(location = cache_dir, verbose = 0)
    return mem


def _expval_fn(engine):
    fn = _EXPVAL.get(engine)
    if fn is None:
        if engine == "symbolic":
            from moment.symbolic.expval_bath_poly import expval_BathPoly
        elif engine == "block":
            from moment.block_sp.expval_bath_poly import expval_BathPoly
        else:
            raise ValueError("unknown engine %r" % (engine,))
        fn = _EXPVAL[engine] = expval_BathPoly
    return fn


def _J(w, lambd, wC, rescale, quadratic):
    """Spectral density in the rescaled units of the moment convention."""
    j = ohmic_J(w, lambd, wC)
    return j / rescale ** 2 if quadratic else j


def _g(w, fam, beta):
    """Weight of a mode of family ``fam``: ``coth(beta*w/2)**fam``.

    The family index counts the anharmonic vertices of a term in the Gaussian
    closure of the quartic bath, so a term with ``f`` vertices carries ``f``
    factors of the thermal variance weight.  Returning one ``coth`` for every
    nonzero family (the behaviour before 2026-12-08) was invisible only because
    the Liouvillian dropped the family before it could reach 2.
    """
    if fam == 0:
        return 1.0
    return (1.0 / mp.tanh(beta * w / 2)) ** fam


def _theta(n, fa = 0, fb = 0, lambd = 0.0, wC = 1.0, beta = 1.0,
           rescale = 1.0, quadratic = False, dps = 31):
    def integrand(w):
        return (2 / mp.pi * _J(w, lambd, wC, rescale, quadratic) * w ** n
                * _g(w, fa, beta) * _g(w, fb, beta))
    with mp.workdps(dps):
        return float(mp.quad(integrand, [0, mp.inf]))


def _eta(n, fa = 0, fb = 0, quantum = True, lambd = 0.0, wC = 1.0,
         beta = 1.0, rescale = 1.0, quadratic = False, dps = 31):
    def integrand(w):
        weight = _g(w, fa, beta) * _g(w, fb, beta)
        j = _J(w, lambd, wC, rescale, quadratic)
        if quantum:
            return 1 / mp.pi * j * w ** n * weight / mp.tanh(beta * w / 2)
        return 2 / (mp.pi * beta) * j * w ** (n - 1) * weight
    with mp.workdps(dps):
        return float(mp.quad(integrand, [0, mp.inf]))


def _expval(bp_str, quantum, engine, lambd, wC, beta, rescale, quadratic, dps,
            cache_dir):
    """Expectation value of one bath string, with the kernels of this cache."""
    mem = _memory(cache_dir)
    params = dict(lambd = lambd, wC = wC, beta = beta, rescale = rescale,
                  quadratic = quadratic, dps = dps)
    theta = functools.partial(mem.cache(_theta), **params)
    # the expectation-value routines call eta with (n, fa, fb), so the case
    # flag is bound here exactly as the wrapper used to bind it
    eta = functools.partial(mem.cache(_eta), quantum = quantum, **params)
    return _expval_fn(engine)(bp_str, theta, eta, quantum = quantum)


def _bind(mem, fn, params):
    return functools.partial(mem.cache(fn), **params)


def memory_cache(lambd, wC, beta, rescale, engine,
                 quadratic: bool = False, cache_dir = "cache",
                 clear: bool = False):
    """Bound ``theta``, ``eta`` and the expectation value in ``cache_dir``.

    ``engine`` selects the expectation-value implementation (``"symbolic"`` or
    ``"block"``).  ``clear`` wipes the directory first; it defaults to False so
    a repeated run reuses the integrals, and should be set only when the
    physics behind an existing cache is no longer trusted.
    """
    mem = _memory(cache_dir)
    if clear:
        mem.clear(warn = False)
    params = dict(lambd = lambd, wC = wC, beta = beta, rescale = rescale,
                  quadratic = quadratic, dps = mp.mp.dps)
    theta = _bind(mem, _theta, params)
    eta = _bind(mem, _eta, params)
    expval = _bind(mem, _expval, dict(params, engine = engine,
                                      cache_dir = cache_dir))
    return theta, eta, expval


# %%
