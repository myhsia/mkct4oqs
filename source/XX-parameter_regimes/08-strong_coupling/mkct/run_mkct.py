# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.size': 14})
import yaml
from math import ceil, floor

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../library"))
from mkct.solver import MKCT_solver
from mkct.runner import do_fft, save_time_cmplx


def main():
    tx, re, im = np.loadtxt("../deom/prop-pol-1.dat", unpack = True)
    C_exact = re + 1j * im
    C_exact /= C_exact[0]

    re, im = np.loadtxt("../moments/moments_quantum.dat", unpack = True)
    Omega_quantum = re + 1j * im

    re, im = np.loadtxt("../moments/moments_classical.dat", unpack = True)
    Omega_classical = re + 1j * im

    re, im = np.loadtxt("../moments/moments_anharmonic.dat", unpack = True)
    Omega_anharmonic = re + 1j * im


    # load the parameters
    with open("../params.yaml", "r") as f:
        params = yaml.safe_load(f)
        rescale = params["scale"]
        Delta = params["Delta"]
        xorder = params["xorder"]
        pade_m = floor(xorder * params["Pade_m"])
        pade_n = ceil (xorder * params["Pade_n"])


    solver_quantum    = MKCT_solver.init(Omega_quantum,     rescale = rescale)
    solver_classical  = MKCT_solver.init(Omega_classical,   rescale = rescale)
    solver_anharmonic = MKCT_solver.init(Omega_anharmonic,  rescale = rescale)

    # t, C = solver.solve_pade(tf=200, dt=0.001, kernel_order=1, pade_order=(9, 10), conv_domain='time')
    xlims = [(0, 3), 1]
    t_quantum, C_quantum       = solver_quantum.solve_pade(
        tf           = 10 * xlims[0][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_classical, C_classical   = solver_classical.solve_pade(
        tf           = 10 * xlims[0][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_anharmonic, C_anharmonic = solver_anharmonic.solve_pade(
        tf           = 10 * xlims[0][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')

    K1t_quantum    = solver_quantum.K1t
    K1t_classical  = solver_classical.K1t
    K1t_anharmonic = solver_anharmonic.K1t

    plt.rc('text', usetex = True)
    plt.rc('text.latex',
           preamble = r'''\usepackage{lmodern, libertine, physics3}
                          \usephxmodu{operator}''')
    with PdfPages('./MKCT@X8-strong_coupling.pdf') as pdf:
        # Figure 1 & 2. Memory Kernel & Autocorrelation Function
        ## MKCT (Quantum) vs. MKCT (Classical) vs. MKCT (Anharmonic)
        fig, axs = plt.subplots(2, 2, sharey = 'row', sharex = 'col',
                                gridspec_kw = {'width_ratios': [1, 1],
                                               'wspace': .1, 'hspace': .2})
        axs[0, 0].set_title(r'$\Re$', x = .96, ha = 'right',
                                      y = .0,  va = 'bottom')
        axs[0, 1].set_title(r'$\Im$', x = .04, ha = 'left',
                                      y = .0,  va = 'bottom')
        axs[1, 0].set_title(r'$\Re$', x = .96, ha = 'right',
                                      y = .88, va = 'top')
        axs[1, 1].set_title(r'$\Im$', x = .04, ha = 'left',
                                      y = .88, va = 'top')
        ylabel = [r"$K_1(t)/K_1(0)$", r"$C_{\mu\mu}(t)/C_{\mu\mu}(0)$"]
        fig.supxlabel('Time', y = 0)
        for i, ax in enumerate(axs.flat):
            row, col = divmod(i, 2)
            ax.set_xlim(xlims[0])
            ax.set_xticks(np.arange(0, int(xlims[0][1] + 1), xlims[1]))
            ax.xaxis.set_tick_params(labelbottom = True)
            ax.ticklabel_format(style = 'sci', axis = 'y',
                                scilimits = (-1, 2), useMathText = True)
            if row == 0:
                ax.axhline(0, color = 'k', ls = '--', lw = 1)
                if col == 0:
                    ax.plot(t_quantum,    K1t_quantum.real,
                            color = 'C0', ls = '-',
                            label = "Quantum")
                    ax.plot(t_classical,  K1t_classical.real,
                            color = 'C3', ls = '-.',
                            label = "Classical")
                    ax.plot(t_anharmonic, K1t_anharmonic.real,
                            color = 'C2', ls = '-.',
                            label = "Anharmonic")
                    ax.set_ylabel(ylabel[row])
                else:
                    ax.plot(t_quantum,    K1t_quantum.imag,
                            color = 'C0', ls = '-',
                            label = "Quantum")
                    ax.plot(t_classical,  K1t_classical.imag,
                            color = 'C3', ls = '-.',
                            label = "Classical")
                    ax.plot(t_anharmonic, K1t_anharmonic.imag,
                            color = 'C2', ls = '-.',
                            label = "Anharmonic")
                    ax.legend(loc = 4)
            else:
                if col == 0:
                    ax.plot(tx,           C_exact.real,
                            color = 'k',  ls = '--',
                            alpha = .6,   lw = 2.5,
                            label = "DEOM")
                    ax.plot(t_quantum,    C_quantum.real,
                            label = "Quantum")
                    ax.plot(t_classical,  C_classical.real,
                            color = 'C3', ls = '-.',
                            label = "Classical")
                    ax.plot(t_anharmonic, C_anharmonic.real,
                            color = 'C2', ls = '-.',
                            label = "Anharmonic")
                    ax.set_ylabel(ylabel[row])
                else:
                    ax.plot(tx,           C_exact.imag,
                            color = 'k',  ls = '--',
                            alpha = .6,   lw = 2.5,
                            label = "DEOM")
                    ax.plot(t_quantum,    C_quantum.imag,
                            label = "Quantum")
                    ax.plot(t_classical,  C_classical.imag,
                            color = 'C3', ls = '-.',
                            label = "Classical")
                    ax.plot(t_anharmonic, C_anharmonic.imag,
                            color = 'C2', ls = '-.',
                            label = "Anharmonic")
                    ax.legend(loc = 1)
            fig.align_ylabels()
            if col != 0: ax.tick_params(left = False)
        pdf.savefig()
        plt.close()


        # Figure 3. Absorption Lineshape Function
        # Zero padding to imr
        ## MKCT (Quantum & Classical) vs. DEOM (Quantum)
        Npad0 = C_exact.size * 10
        Npad1 = C_quantum.size * 10
        Npad2 = C_classical.size * 10
        Npad3 = C_anharmonic.size * 10
        wx,  Cwx  = do_fft(tx,           C_exact,      Npad0)
        w_q, Cw_q = do_fft(t_quantum,    C_quantum,    Npad1)
        w_c, Cw_c = do_fft(t_classical,  C_classical,  Npad2)
        w_a, Cw_a = do_fft(t_anharmonic, C_anharmonic, Npad3)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot((wx - Delta),  Cwx.real,
                color = 'k',  ls = '--',
                alpha = .6,  lw = 2.5,
                label = "DEOM")
        ax.plot((w_q - Delta), Cw_q.real,
                label = "Quantum")
        ax.plot((w_c - Delta), Cw_c.real,
                color = 'C3', ls = '-.',
                label = "Classical")
        ax.plot((w_a - Delta), Cw_a.real,
                color = 'C2', ls = '-.',
                label = "Anharmonic")
        ax.axvline(0, color = 'k', ls = '--', lw = 1)
        L = 10
        ax.set_xlim(-L, +L)
        ax.set_xlabel(r"$\omega/\Delta$")
        ax.set_ylabel(r"$I(\omega)$ (arb. units)")
        ax.legend(loc = 1)
        pdf.savefig()
        plt.close()

   # Save the results for final production plots
    K1t_original_scale_quantum    = K1t_quantum / rescale**2
    K1t_original_scale_classical  = K1t_classical / rescale**2
    K1t_original_scale_anharmonic = K1t_anharmonic / rescale**2

    save_time_cmplx(t_quantum, K1t_original_scale_quantum,
                    "K1t_quantum.dat",    identifier = "K1_q(t)")
    save_time_cmplx(t_classical, K1t_original_scale_classical,
                    "K1t_classical.dat",  identifier = "K1_c(t)")
    save_time_cmplx(t_classical, K1t_original_scale_anharmonic,
                    "K1t_anharmonic.dat", identifier = "K1_a(t)")
    save_time_cmplx(t_quantum, C_quantum,
                    "C_quantum.dat",      identifier = "C_q(t)")
    save_time_cmplx(t_classical, C_classical,
                    "C_classical.dat",    identifier = "C_c(t)")
    save_time_cmplx(t_anharmonic, C_anharmonic,
                    "C_anharmonic.dat",   identifier = "C_a(t)")




if __name__ == "__main__":
    main()

# %%
