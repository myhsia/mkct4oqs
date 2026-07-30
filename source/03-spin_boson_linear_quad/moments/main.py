# %%
import mpmath as mp
mp.dps = 31
import numpy as np
import yaml, os, sys, argparse
from joblib import Memory
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../library"))
from liouvillian.poly_moments import poly_moments
from liouvillian.expval_bath_poly import expval_BathPoly


cache_dir = "cache"
memory = Memory(location = cache_dir, verbose = 0)
memory.clear(warn = False)

# load the parameters
with open("../params.yaml", "r") as f:
    params = yaml.safe_load(f)
    rescale = params["scale"]

# Define the parameters
Nmax_Omega = params["Pade_m"] + params["Pade_n"] + 2
Nmax_auxOmega = params["Nmax_auxOmega"]
xorder = params["xorder"]

lambd = params["lambd"]
wD = params["wD"]
Omega = params["Omega"]
Delta = params["Delta"]
beta = params["beta"]
theta_B = params["theta_B"]
wB = 1.0
_eta = params["eta"]
anharmon = params["anharmon"]

# rescale the parameters to avoid numerical issues
beta /= rescale
wD, wB, Omega, Delta, lambd = [
    x * rescale for x in [wD, wB, Omega, Delta, lambd]]

# Quadratic coupling
# parameters adapted from https://doi.org/10.1063/5.0134700.
# In the convention of this file, poly_coeffs has the dimension of
# energy, hence the J(w) will have the dimension of 1/[w]
# So we rescaled the spectral density here
alp0 = lambd * theta_B**2
alp1 = -(2.0 * lambd * wB)**0.5 * theta_B**2
alp2 = 0.5 * wB * (theta_B**2 - 1.0)
poly_coeffs = [alp2, alp1, alp0]

INF = np.inf

sx = np.array([[0, 1], [1, 0]])
sz = np.array([[1, 0], [0, -1]])
Hs = np.array([[0, 0], [0, Delta]])
V  = np.array([[0, 0], [0, 1]])

# Basis operators: single
A_mono = sx
# Basis operators: spans the entire 2x2 space
A_list = np.zeros((4, 2, 2), dtype = np.float64)
A_list[0, 0, 0] = 1
A_list[1, 0, 1] = 1
A_list[2, 1, 0] = 1
A_list[3, 1, 1] = 1
n = A_list.shape[0]
# Initial system density matrix: single
# This basically assmues the initial time density matrix is ρ = σ_0 ⊗ ρ_B
# σ_0 is the initial system density matrix and ρ_B is the bath density matrix
sigma_0_mono = np.diagflat([1+0.j, 0])
# Initial system density matrix: spans the entire 2x2 space
sigma_0_list = np.zeros((n, n, 2, 2), dtype = np.float64)
for i in range(n):
    for j in range(n):
        sigma_0_list[i, j] = np.dot(A_list[i], A_list[j].T.conj()).T


def J_mp(w):
    return 2.0 * w * _eta * mp.exp(-w / wD) / rescale**2


@memory.cache
def theta(n: int):
    def integrand(w):
        return 2 / mp.pi * J_mp(w) * w**n

    val_mp = mp.quad(integrand, [0, mp.inf])
    return float(val_mp)


@memory.cache
def eta(n: int, quantum: bool = True):
    def integrand(w):
        if quantum:
            return 1 / mp.pi * J_mp(w) * w**n / mp.tanh(beta * w / 2)
        else:
            return 2.0 / (mp.pi * beta) * J_mp(w) * w**(n-1)

    val_mp = mp.quad(integrand, [0, mp.inf])
    return float(val_mp)


@memory.cache
def expval_BathPoly_wrapper(bp_str: str, quantum: bool = True,
                           ) -> complex:
    # Create lambda wrappers that bake in the current quantum flag
    _theta = lambda n: theta(n)
    _eta   = lambda n: eta(n, quantum = quantum)
    return expval_BathPoly(bp_str, _theta, _eta,
                           quantum = quantum)


def main():
    parser = argparse.ArgumentParser(
        description = "Parse command-line arguments for job settings.")

    # Define expected arguments
    parser.add_argument("-njobs", type = int, default = -1,
                        help = "Number of jobs to run in parallel")
    parser.add_argument("-inner_max_num_threads", type = int,
                        default = 1, help = "Max number of threads per job")

    args = parser.parse_args()
    njobs = args.njobs
    inner_max_num_threads = args.inner_max_num_threads

    cases = [
        (True,  0.0,      A_mono, sigma_0_mono, "scalar"),
        (False, 0.0,      A_mono, sigma_0_mono, "scalar"),
        (False, anharmon, A_mono, sigma_0_mono, "scalar"),
        (True,  0.0,      A_list, sigma_0_list, "matrix"),
        (False, 0.0,      A_list, sigma_0_list, "matrix"),
        (False, anharmon, A_list, sigma_0_list, "matrix")
    ]
    for _quantum, _anharmon, _A, _sigma_0, _projection in cases:
        poly_moments(
            poly_coeffs,
            Nmax_Omega, Nmax_auxOmega,
            xorder,
            Hs, V, _A, _sigma_0,
            lambda n: theta(n),
            lambda n: eta(n, quantum = _quantum),
            lambda bp_str: expval_BathPoly_wrapper(bp_str, quantum = _quantum),
            njobs = njobs, innermax = inner_max_num_threads,
            quantum = _quantum, anharmon = _anharmon, beta = beta,
            projection = _projection)


if __name__ == "__main__":
    main()
