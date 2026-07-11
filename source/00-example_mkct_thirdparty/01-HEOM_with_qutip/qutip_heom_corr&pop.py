# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.size': 14})
from qutip import (
    about, basis, brmesolve, destroy, expect, liouvillian,
    qeye, sigmax, sigmay, sigmaz, spost, spre, tensor
)
from qutip.core.environment import OhmicEnvironment
from qutip.solver.heom import HEOMSolver, HSolverDL


def Pauli(arg):
    mapping = {'x': sigmax(), 'y': sigmay(), 'z': sigmaz()}
    if arg == ":" or arg == slice(None):
        return [sigmax(), sigmay(), sigmaz()]
    return mapping.get(arg, "Invalid input. Use 'x', 'y', 'z', or ':'.")

def main():
    # Parameters
    Delta = 1.0
    Omega = [0.0, 1.0]
    beta = 1.0
    wD = 1.0
    lambd = 0.1
    Lmax = 5

    dt = 0.01
    tf = 50

    def H_sys(Omega):
        Hs = Delta / 2 * Pauli('z') + Omega / 2 * Pauli('x')
        return Hs
    V = Pauli('z') / 2

    psi0 = basis(2, 0)
    rho0 = psi0 * psi0.dag()


    # Fig 1.
    ## ohmic spectral density
    env = OhmicEnvironment(
        T = 1/beta,
        alpha = 2*lambd,
        wc = wD,
        s = 1.0,
    )

    ## decompose
    tlist = np.linspace(0, 10, 100)
    approx_env, fit_info = env.approximate(
        method = "espira-I",
        tlist = tlist,
        Nr = 4
    )
    print(fit_info)
    w = np.linspace(0, 5, 1000)
    Jw_approx = approx_env.spectral_density(w)
    Jw_exact = env.spectral_density(w)


    # Fig 2 & 3.
    # tlist = np.arange(0, tf+dt, dt)
    tlist = np.linspace(0, tf, int(tf/dt))
    default_options = {
        "nsteps": 1500,
        "store_states": True,
        "rtol": 1e-12,
        "atol": 1e-12,
        "method": "vern9",
        "progress_bar": "enhanced",
    }

    # Fig 2.
    ## use the approximated environment to set up HEOM solver
    HEOMMats = HEOMSolver(H_sys(Omega[0]), (approx_env,V), max_depth = Lmax, options = default_options)
    # propagate
    # to calculate <A(t) B(0)>,
    # we evolve B*rho0 forward in time and measure A at each time step
    A = B = Pauli('x')

    Brho = B * rho0
    heom_res = HEOMMats.run(Brho, tlist)
    C_AB = expect(A, heom_res.states)


    # Fig 3.
    ## use the approximated environment to set up HEOM solver
    HEOMMats = HEOMSolver(H_sys(Omega[1]), (approx_env,V), max_depth = Lmax, options = default_options)
    # propagate
    res_heom = HEOMMats.run(rho0, tlist)

    sz_t = expect(Pauli('z'), res_heom.states)
    sx_t = expect(Pauli('x'), res_heom.states)
    rho_t = np.zeros((tlist.size, 2, 2), dtype = np.complex128)
    for i, state in enumerate(res_heom.states):
        rho_t[i] = state.ptrace(0).full()


    plt.rc('text', usetex = True)
    plt.rc('text.latex',
           preamble = r'''\usepackage{lmodern, libertine, physics3}
                          \usephxmodu{operator}''')
    with PdfPages('./HEOM@TEST.pdf') as pdf:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(w, Jw_exact, label = "Exact", c = 'k')
        ax.plot(w, Jw_approx, label = "Prony fit", c = 'r', ls = '--')
        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"$J(\omega)$")
        ax.legend()
        pdf.savefig()
        plt.close()

        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(tlist, C_AB.real, c = 'b',
                label = r"$\Re[\langle A(t)B(0)\rangle]$")
        ax.plot(tlist, C_AB.imag, c = 'r',
                label = r"$\Im[\langle A(t)B(0)\rangle]$")
        ax.set_xlabel("Time")
        ax.set_xlim(0, 50)
        ax.set_ylabel("Expectation values")
        ax.set_ylim(-1, 1)
        ax.set_yticks(np.arange(-1, 1.5, .5))
        ax.legend()
        pdf.savefig()
        plt.close()


        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(tlist, sz_t, label = r"$\langle \sigma_z \rangle$")
        ax.plot(tlist, sx_t, label = r"$\langle \sigma_x \rangle$")
        ax.set_xlabel("Time")
        ax.set_xlim(0, 50)
        ax.set_ylabel("Expectation values")
        ax.set_ylim(-1, 1)
        ax.set_yticks(np.arange(-1, 1.5, .5))
        ax.legend()
        pdf.savefig()
        plt.close()

if __name__ == "__main__":
    main()



# %%
