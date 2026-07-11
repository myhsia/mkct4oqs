# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.size': 14})
import yaml

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../library"))
from cf_mkct.kernel import CF_solver


with open("../params.yaml", "r") as f:
        params = yaml.safe_load(f)
        rescale = params["scale"]

def main():
    kernel_quantum, t1 = CF_solver(
        moments_path       = "../moments/moments_quantum.dat",
        tilde_moments_path = "../moments/tilde_moments_quantum.dat")
    kernel_classical, t1 = CF_solver(
        moments_path       = "../moments/moments_classical.dat",
        tilde_moments_path = "../moments/tilde_moments_classical.dat")
    xlims = [(0, 81), (342, 450)]

    plt.rc('text', usetex = True)
    plt.rc('text.latex',
           preamble = r'''\usepackage{lmodern, libertine, physics3}
                          \usephxmodu{operator}''')
    with PdfPages('./CF-MKCT@03-spin_boson_linear_quad.pdf') as pdf:
        # CF-MKCT Quantum vs. Classical
        ## Kernel
        fig, axs = plt.subplots(2, 2, sharey = 'row', sharex = 'col',
                                gridspec_kw = {'width_ratios': [3, 2],
                                               'wspace': .05, 'hspace': 0})
        ylabels = [r"$\Re[K_1(t)/K_1(0)]$", r"$\Im[K_1(t)/K_1(0)]$"]
        fig.supxlabel(r'Time ($t$)', y = 0)
        for i, ax in enumerate(axs.flat):
            row, col = divmod(i, 2)
            ax.ticklabel_format(style = 'sci', axis = 'y',
                                scilimits = (-1, 2), useMathText = True)
            if row == 0:
                ax.plot(t1, kernel_quantum[1].real,
                        label = "Quantum")
                ax.plot(t1, kernel_classical[1].real,
                        color = 'C3', ls = '-.',
                        label = "Classical")
            else:
                ax.plot(t1, kernel_quantum[1].imag,
                        label = "Quantum")
                ax.plot(t1, kernel_classical[1].imag,
                        color = 'C3', ls = '-.',
                        label = "Classical")
                ax.set_xticks(np.concatenate((
                    np.arange(0, int(xlims[0][1] + 1),
                              (xlims[0][1] - xlims[0][0])/5.4),
                   -np.arange(-xlims[1][1], -int(xlims[1][0] - 1),
                              (xlims[1][1] - xlims[1][0])/2.4))))
            ax.set_xlim(xlims[col])
            if col == 0:
                ax.set_ylabel(ylabels[row])
            else:
                ax.tick_params(left = False)
            fig.align_ylabels()
            if row == 0 and col == 1: ax.legend(loc = 1)
        pdf.savefig()
        plt.close()
        ## Frequency
        fig = plt.figure()
        fig.supxlabel(r'Frequency ($\omega - \Delta$)', y = 0)
        L = 1.2
        Delta = [t1[int(+.5 * np.argmax(abs(kernel_classical[0].real))
                        +.5 * np.argmax(abs(kernel_quantum  [0].real)))],
                 t1[int(+.5 * np.argmax(abs(kernel_classical[0].imag))
                        +.5 * np.argmax(abs(kernel_quantum  [0].imag)))]]

        gs = fig.add_gridspec(nrows = 1, ncols = 2, wspace = .0625)
        axs = gs.subplots(sharey = True)
        axs[0].ticklabel_format(style = 'sci', axis = 'y',
                            scilimits = (-1, 2), useMathText = True)
        axs[1].tick_params(left = False)
        axs[0].set_title(r'$\Re$', x = .96, ha = 'right',
                                   y = .0,  va = 'bottom')
        axs[1].set_title(r'$\Im$', x = .04, ha = 'left',
                                   y = .0,  va = 'bottom')
        ax = axs[0]
        ax.set_xlim(-L, +L)
        ax.plot(t1-Delta[0], kernel_quantum[0].real,
                label = "Quantum")
        ax.plot(t1-Delta[0], kernel_classical[0].real,
                color = 'C3', ls = '-.',
                label = "Classical")
        ax.legend(loc = 2)
        ax = axs[1]
        ax.set_xlim(-L, +L)
        ax.plot(t1-Delta[1], kernel_quantum[0].imag,
                label = "Quantum")
        ax.plot(t1-Delta[1], kernel_classical[0].imag,
                color = 'C3', ls = '-.',
                label = "Classical")
        pdf.savefig()
        plt.close()


if __name__ == "__main__":
    main()
# %%
