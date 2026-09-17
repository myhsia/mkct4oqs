# %%
# 1. Requirements
import argparse
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "./library"))
sys.pycache_prefix = os.path.abspath("./output/pycache")
from surface_hopping import bath, mash, fssh
from fsutils import load_config, save_time
from pltools import parse_xlims


# 2. Arguments
parser = argparse.ArgumentParser(
    description = "Surface-hopping reference dynamics for the spin-boson model.")
parser.add_argument("prefix", nargs = "?", default = None,
                    help = "Config prefix (default: run RUNLIST)")
parser.add_argument("-method", choices = ["mash", "fssh"], default = "mash",
                    help = "Trajectory method")
parser.add_argument("-quantum", type = int, default = 1,
                    help = "1 = Wigner (quantum) bath sampling, 0 = classical")
parser.add_argument("-anharm", type = int, default = 0,
                    help = "1 = quartic (anharmonic) bath, 0 = harmonic")
parser.add_argument("-n_traj", type = int, default = 40000,
                    help = "Number of trajectories")
parser.add_argument("-N", type = int, default = 200,
                    help = "Number of bath modes")
parser.add_argument("-wmax_factor", type = float, default = 10.0,
                    help = "Quadrature cutoff, in units of wC")
parser.add_argument("-dt", type = float, default = 0.005,
                    help = "Output time step")
parser.add_argument("-seed", type = int, default = 0,
                    help = "RNG seed")
args = parser.parse_args()

QUANTUM = bool(args.quantum)
ANHARMON = bool(args.anharm)


def main(prefix: str, method: str = "mash", quantum: bool = True,
         anharm: bool = False, n_traj: int = 40000, N: int = 200,
         wmax_factor: float = 10.0, dt: float = 0.005, seed: int = 0):
    # 3. Parameters (physical values; ``scale`` is a numerical device only)
    params = load_config(prefix)
    ws     = params["ws"]
    Omega  = params["Omega"]
    lambd  = params["lambd"]
    wC     = params["wC"]
    beta   = params["beta"]
    quadratic = params["quadratic"]
    if quadratic:
        raise NotImplementedError(
            "Quadratic (QSBM) coupling is handled in the anharmonic phase.")
    a = float(params["anharmon"]) * np.sqrt(7.0 / 6.0) if anharm else 0.0
    xlims = parse_xlims(params["xlims"], reorder = True)
    tf    = xlims[0][1]
    t     = np.linspace(0.0, tf, int(tf / dt) + 1)
    omega, c = bath.ohmic_modes(lambd, wC, N = N, wmax_factor = wmax_factor)

    tag = method + ("_ah" if anharm else "")
    outdir = "./output/data/" + prefix
    print(f"[{prefix}] {tag}: N={N} n_traj={n_traj} tf={tf:g} "
          f"beta={beta} wC={wC} lambd={lambd} a={a:.4f}")

    # 4. Dynamics
    if method == "mash":
        res = mash.run_observables(ws, Omega, omega, c, beta, t, quantum = quantum,
                                   anharmon = a, n_traj = n_traj, seed = seed)
    else:
        psi0 = np.array([1.0, 0.0], dtype = complex)
        res = fssh.run_observables(ws, Omega, omega, c, beta, t, psi0,
                                   quantum = quantum, anharmon = a,
                                   n_traj = n_traj, seed = seed)

    # 5. Save to npz (same schema as mkct_matrix.py / heom.py)
    save_time(t, res["pop"],
              outdir, "pop_" + tag + ".npz", identifier = "P", compress = True)
    save_time(t, res["cohe_p"],
              outdir, "cohe_" + tag + ".npz", identifier = "S+", compress = True)
    save_time(t, res["cohe_m"],
              outdir, "cohem_" + tag + ".npz", identifier = "S-", compress = True)
    if "Cmu" in res:
        save_time(t, res["Cmu"],
                  outdir, "corr_" + tag + ".npz",
                  identifier = "⟨μ(t)μ(0)⟩", compress = True)
        save_time(t, res["Cx"],
                  outdir, "xorr_" + tag + ".npz",
                  identifier = "⟨Sx(t)Sy(0)⟩", compress = True)


RUNLIST = [
    "A-base_line",
    "B-slow_system",
    "C-no_bias",
    "D-weak_tunneling",
    "E-strong_tunneling",
    "F-fast_bath",
    "G-slow_bath",
    "H-lowT",
    "I-highT",
    "J-weak_coupling",
    "K-strong_coupling",
    "L-linear_quad",
]
if __name__ == "__main__":
    for prefix in ([args.prefix] if args.prefix else RUNLIST):
        main(prefix, method = args.method, quantum = QUANTUM, anharm = ANHARMON,
             n_traj = args.n_traj, N = args.N, wmax_factor = args.wmax_factor,
             dt = args.dt, seed = args.seed)

# %%
