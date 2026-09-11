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
from pltools import GridPlt

# 2. Common Configurations
## 2.1 Basis operators
X, Y = Qobj(Pauli("x")), Qobj(Pauli("y"))
S_plus, S_minus = 0.5 * (X + 1j * Y), 0.5 * (X - 1j * Y)
P_list = [Qobj(basis(2, 0, kind = "ketbra")),
          Qobj(basis(2, 1, kind = "ketbra"))]
## 2.2 Initial system density matrix
rho0      = Qobj(basis(2, 0, kind = "ketbra"))
chi       = 0.5 * basis(2, 0, "ket") + np.sqrt(3)/2 * basis(2, 1, "ket")
rho0_xorr = Qobj(chi @ chi.conj().T)

def main(prefix: str):
    # 3. Parameter
    ## 3.1 Loading parameters from YAML
    Lmax = 5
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
    # Auto-correlation <Sx(t)Sx(0)>: evolve X*rho0
    heom_corr = HEOMMats.run(X * rho0, tlist * tscale)
    C_mu = expect(X, heom_corr.states)
    C_mu /= C_mu[0]
    # Cross-correlation <Sx(t)Sy(0)>: evolve Y*rho0_xorr
    heom_xorr = HEOMMats.run(Y * rho0_xorr, tlist * tscale)
    C_x = expect(X, heom_xorr.states)
    # Single-time quantities: evolve rho0
    res_heom = HEOMMats.run(rho0, tlist * tscale)
    P0_t   = expect(P_list[0], res_heom.states)
    P1_t   = expect(P_list[1], res_heom.states)
    cohe_p = expect(S_plus,  res_heom.states)
    cohe_m = expect(S_minus, res_heom.states)

    # 5. Plotting
    variant = ("k", "-", 1.5, 1.0)
    with PdfPages("./output/figures/HEOM@" + prefix + ".pdf") as pdf:
        (x_min, x_max), x_step = xlims
        # Figure 1. Populations
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(tlist, P0_t, color = "C3", ls = "-", lw = 1.5, alpha = 1.0,
                label = r"\ttfamily HEOM")
        ax.plot(tlist, P1_t, color = "C3", ls = "-", lw = 1.5, alpha = 0.5)
        ax.set_xlabel(r"Time")
        ax.set_xlim(xlims[0])
        ax.set_xticks(np.arange(x_min, x_max + x_step, x_step))
        ax.set_ylabel(r"Population",
                      rotation = 270, labelpad = 15)
        ax.yaxis.set_label_position("right")
        ax.set_ylim(-.05, 1.05)
        ax.set_yticks(np.arange(0.0, 1.5, .5))
        plt.legend(mode = "expand",     bbox_to_anchor = (0, 1.02, 1, 0.2),
                   loc  = "lower left", borderaxespad  = 0, ncol = 4)
        pdf.savefig(fig)
        plt.close(fig)

        # Figure 2. Autocorrelation & Crossing Correlation Function
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{S_x(t) S_x(0)}$",
                         r"$\expval*{S_x(t) S_y(0)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            cut       = False,
            plot_data = [
                [(tlist, C_mu, *variant, [-1, 1, 4],
                  r"\ttfamily HEOM")],
                [(tlist, C_x, *variant, [-1, 1, 4],
                  r"\ttfamily HEOM")]],
            pdf = pdf, close_fig = True
        )

        # Figure 3. Coherence ±
        GridPlt.reim4gridplt(
            biylabel  = [r"$\expval*{S_+(t)}$", r"$\expval*{S_-(t)}$"],
            supxlabel = "Time",
            xlims     = xlims,
            cut       = False,
            plot_data = [
                [(tlist, cohe_p, *variant, [-.5, .5, 4],
                  r"\ttfamily HEOM")],
                [(tlist, cohe_m, *variant, [-.5, .5, 4],
                  r"\ttfamily HEOM")]],
            pdf = pdf, close_fig = True
        )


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
