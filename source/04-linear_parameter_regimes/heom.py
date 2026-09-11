# %%
# 1. Requirements
import mpmath as mp
mp.dps = 31
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({
    'font.size': 14, "text.usetex": True,
    "text.latex.preamble": r'''\usepackage{physics3}
                               \usephxmodu{operator}
                               \usepackage{libertine, libertinust1math}'''
})
import os, sys
from qutip import expect, Qobj
from qutip.core.environment import OhmicEnvironment
from qutip.solver.heom import HEOMSolver
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from sharecfg import load_config
from models import spin_boson
from matools import basis, Pauli

# 2. Common Configurations
## 2.1 Basis operators
A = B = Qobj(Pauli("x"))
## 2.2 Initial system density matrix
rho0 = Qobj(basis(2, 0, kind = "ketbra"))

def main(prefix: str):
    # 3. Parameter
    ## 3.1 Loading parameters from YAML
    Lmax = 10
    params        = load_config(prefix)
    linear        = params["linear"]
    quadratic     = params["quadratic"]
    rescale       = params["scale"]
    lambd         = params["lambd"]
    theta_B       = params["theta_B"]
    wB            = params["wB"]
    wC            = params["wC"]
    Omega         = params["Omega"]
    ws            = params["ws"]
    beta          = params["beta"]
    anharmon      = float(params["anharmon"] * mp.sqrt(7/6))
    raw_xlims     = params["xlims"]
    xlims         = [tuple(x) if isinstance(x, list) else x \
                     for x in raw_xlims]
    ## 4.2 Rescale the parameters to avoid numerical issues
    beta /= rescale
    wC, Omega, ws, lambd, wB, anharmon = [x * rescale \
                                for x in [wC, Omega, ws, lambd, wB, anharmon]]
    tf     = xlims[0][1]
    dt     = 1e-3
    tscale = 1/rescale
    tlist  = np.linspace(0, tf,  int(tf/dt))
    wlist  = np.linspace(0, 100, int(1e3))
    ## 3.2 System Hamiltonian, Interaction Operator
    Hs, V = spin_boson(
        model = "QSBM" if quadratic else "LSBM",
        ws    = ws, Omega = Omega, nohalf = True)
    # 4. Calculation
    ## 4.1 Setup
    #### 4.1.1 Environment & Decompose
    env = OhmicEnvironment(
        T     = 1 / beta,
        alpha = np.pi * lambd / wC,
        wc    = wC,
        s     = 1.0,
    )
    approx_env, fit_info = env.approximate(
        method   = "espira-I",
        tlist    = wlist,
        Nr       = 4,
        Ni       = 4,
        separate = True,
    )
    #### 4.1.2 Use the approximated environment to set up HEOM solver
    default_options = {
        "nsteps": 1500,
        "store_states": True,
        "rtol": 1e-12,
        "atol": 1e-12,
        "method": "vern9",
        "progress_bar": "enhanced",
    }
    HEOMMats = HEOMSolver(Qobj(Hs), (approx_env, Qobj(V)),
                          max_depth = Lmax, options = default_options)
    ## 4.2 Propagate
    #### - To calculate <A(t) B(0)>, we evolve B*rho0 forward in time and
    ####   measure A at each time step
    heom_res  = HEOMMats.run(B * rho0, tlist * tscale)
    res_heom  = HEOMMats.run(    rho0, tlist * tscale)
    C_AB = expect(A, heom_res.states)

    sz_t = expect(Qobj(Pauli("z")), res_heom.states)
    sx_t = expect(Qobj(Pauli("x")), res_heom.states)
    rho_t = np.zeros((tlist.size, 2, 2), dtype = np.complex128)
    for i, state in enumerate(res_heom.states):
        rho_t[i] = state.ptrace(0).full()

    # 5. Plotting
    with PdfPages("./output/figures/HEOM@" + prefix + ".pdf") as pdf:
        # Figure 1. Correlation Function
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(tlist, C_AB.real, c = 'b',
                label = r"$\Re[\langle A(t)B(0)\rangle]$")
        ax.plot(tlist, C_AB.imag, c = 'r',
                label = r"$\Im[\langle A(t)B(0)\rangle]$")
        ax.set_xlabel("Time")
        ax.set_xlim(0, tf)
        ax.set_xticks(np.arange(0, 4*tf/3, tf/3))
        ax.set_ylabel("Expectation values")
        ax.set_ylim(-1.1, 1.1)
        ax.set_yticks(np.arange(-1, 1.5, .5))
        ax.legend()
        pdf.savefig()
        plt.close()
        # Figure 2. Population
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(tlist, sz_t, label = r"$\langle \sigma_z \rangle$")
        ax.plot(tlist, sx_t, label = r"$\langle \sigma_x \rangle$")
        ax.set_xlabel("Time")
        ax.set_xlim(0, tf)
        ax.set_xticks(np.arange(0, 4*tf/3, tf/3))
        ax.set_ylabel("Expectation values")
        ax.set_ylim(-1.1, 1.1)
        ax.set_yticks(np.arange(-1, 1.5, .5))
        ax.legend()
        pdf.savefig()
        plt.close()


RUNLIST  = [
    "40-base_line",
    "41-slow_system",
    "42-no_bias",
    "43-weak_tunneling",
    "44-strong_tunneling",
    "45-fast_bath",
    "46-slow_bath",
    "47-lowT",
    "48-highT",
    "49-weak_coupling",
    "4X-strong_coupling",
]
if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix)

# %%
