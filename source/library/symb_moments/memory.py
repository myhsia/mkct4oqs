import mpmath as mp
from joblib import Memory


def memory_cache(J_mp, rescale, beta, expval_BathPoly,
                 quadratic: bool = False, cache_dir = "cache"):
    """
    Initializes joblib Memory in the specified cache_dir and returns
    folder-bound instances of `theta`, `eta`, and `expval_BathPoly_wrapper`.
    """
    memory = Memory(location = cache_dir, verbose = 0)
    memory.clear(warn = False)
    def J_mp_rescaled(w):
        return J_mp(w) / rescale**2 if quadratic else J_mp(w)

    @memory.cache
    def theta(n: int):
        def integrand(w):
            return 2 / mp.pi * J_mp_rescaled(w) * w**n

        val_mp = mp.quad(integrand, [0, mp.inf])
        return float(val_mp)

    @memory.cache
    def eta(n: int, quantum: bool = True):
        def integrand(w):
            if quantum:
                return 1.0 / mp.pi * J_mp_rescaled(w) * w**n / \
                    mp.tanh(beta * w / 2)
            else:
                return 2.0 / (mp.pi * beta) * J_mp_rescaled(w) * w**(n - 1)

        val_mp = mp.quad(integrand, [0, mp.inf])
        return float(val_mp)

    @memory.cache
    def expval_BathPoly_wrapper(bp_str: str, quantum: bool = True) -> complex:
        # Create lambda wrappers that bake in the current quantum flag
        _theta = lambda n: theta(n)
        _eta = lambda n: eta(n, quantum = quantum)
        return expval_BathPoly(bp_str, _theta, _eta, quantum = quantum)

    return theta, eta, expval_BathPoly_wrapper
