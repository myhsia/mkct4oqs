# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import yaml, os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from mkct_pade_matrix.mkct_solver import MKCT_solver
from pade_mkct.runner import do_fft, save_time_cmplx
from matools import Pauli, basis, load_moments_mat, get_expval_ABrho0
from pltools import GridPlt


# Use the kernel to compute the populations, coherence, and correlation
X, Y  = Pauli("x"), Pauli("y")
chi   = 1/2 * basis(2, 0, "ket") + np.sqrt(3)/2 * basis(2, 1, "ket")
rho0  = {"he+rr": basis(2, 0, "ketbra"), "xorr": chi @ chi.conj().T}
A     = {"cohe": 0.5 * (X + 1j * Y), "corr": X, "xorr": X}
Brho0 = {"cohe":     rho0["he+rr"],
         "corr": X @ rho0["he+rr"],
         "xorr": Y @ rho0["xorr"]}
# Basis: |0><0|, |0><1|, |1><0|, |1><1|
basis_list = [basis(2, (0, 0)),
              basis(2, (0, 1)),
              basis(2, (1, 0)),
              basis(2, (1, 1))]
# Projectors: project onto the i-th basis state |i><i|
P_list     = [basis(2, 0, kind = "ketbra"),
              basis(2, 1, kind = "ketbra")]


def main(prefix: str, variants: np.array):
    names = list(variants)
    # 2. Loading parameters and data
    with open(os.path.join("./config/", prefix + ".yaml"), "r") as f:
        params    = yaml.safe_load(f)
        pade_m    = params["Pade_m"]
        pade_n    = params["Pade_n"]
        rescale   = params["scale"]
        raw_xlims = params["xlims"]
        xlims     = [tuple(x) if isinstance(x, list) else x for x in raw_xlims]
    dt      = 0.01
    # Parepare the solver
    moments = {}
    for name in names:
        moments[name] = load_moments_mat("./output/moments/" + prefix + "/" +
                                         "pop_moments_" + name + ".dat")

    # solve the MKCT equations
    results = {}
    for name in names:
        solver = MKCT_solver.init(moments[name], rescale = rescale)
        t, Ct = solver.solve_pade(
            tf           = 20 * xlims[0][1],
            tfout        = xlims[0][1],
            dt           = dt,
            kernel_order = 1,
            pade_order   = (pade_m, pade_n),
            conv_domain  = 'time',
            pade_backend = 'scipy',
            rtol         = 1e-8
        )
        K1 = solver.K1t[:t.size]
        print(f"{Ct.shape = }")
        # Allocate the result for populations over time
        pop = np.zeros((len(t), 2), dtype = np.complex128)
        # Populations: via autocorrelation C(t)
        for i in range(2):
            proj = P_list[i]
            B_rho0 = rho0["he+rr"]
            pop[:, i] = get_expval_ABrho0(Ct, proj, B_rho0, basis_list)
        # Coherence
        cohe = get_expval_ABrho0(Ct, A["cohe"], Brho0["cohe"], basis_list)
        # Auto correlation
        C_mu = get_expval_ABrho0(Ct, A["corr"], Brho0["corr"], basis_list)
        C_mu /= C_mu[0]
        # Xing correlation
        C_x = get_expval_ABrho0(Ct, A["xorr"], Brho0["xorr"], basis_list)
        w, Cw = do_fft(t, C_x, C_x.size * 10, inversew = False)
        results[name] = (t, pop.real, cohe, C_mu, C_x, w, Cw, K1, Ct)
    # Plotting
    with PdfPages("./output/figures/MKCT@matrix_" + prefix + ".pdf") as pdf:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        # Figure 1. Populations
        for n in names:
            p, q = names[names.index(n) % 2], names[2 + names.index(n) % 2]
            t, P, _, _, _, _, _, _, _ = results[n]
            ax.plot(t, P[:, 0],
                    color = variants[n][0], ls = variants[n][1], 
                    alpha = variants[p][3], lw = variants[p][2],
                    label = r"\ttfamily " + n.upper())
            ax.plot(t, P[:, 1],
                    color = variants[n][0], ls = variants[n][1],
                    alpha = variants[q][3], lw = variants[q][2])
        ax.set_xlabel(r"Time")
        ax.set_xlim(xlims[0])
        ax.set_xticks(np.arange(0, xlims[0][1] + xlims[1], xlims[1]))
        ax.set_ylabel(r"Population",
                      rotation = 270, labelpad = 15)
        ax.yaxis.set_label_position("right")
        ax.set_ylim(-.05, 1.05)
        ax.set_yticks(np.arange(0.0, 1.5, .5))
        plt.legend(mode = "expand",     bbox_to_anchor = (0, 1.02, 1, 0.2),
                   loc  = "lower left", borderaxespad  = 0, ncol = 4)
        pdf.savefig(fig)
        plt.close(fig)

        # Figure 3 & 4. Coherence & Autocorrelation Function
        GridPlt.reim4gridplt(
            biylabel  = [r"Coherence", r"Auto Correlation"],
            supxlabel = "Time",
            xlims     = xlims,
            cut       = False,
            plot_data = [
                [(results[n][0], results[n][2], *variants[n],
                  r"\ttfamily " + n.upper()) for n in variants],
                [(results[n][0], results[n][3], *variants[n],
                  r"\ttfamily " + n.upper()) for n in variants]],
            pdf = pdf, close_fig = True
        )

        # Figure 5 & 6. Crossing Correlation & Spectrum
        fig = plt.figure()
        ax = fig.add_subplot(111)
        for n in names:
            p, q = names[names.index(n) % 2], names[2 + names.index(n) % 2]
            t, _, _, _, C_x, _, _, _, _ = results[n]
            ax.plot(t, C_x.real,
                    color = variants[n][0], ls = variants[n][1], 
                    alpha = variants[p][3], lw = variants[p][2],
                    label = r"\ttfamily " + n.upper())
            ax.plot(t, C_x.imag,
                    color = variants[n][0], ls = variants[n][1],
                    alpha = variants[q][3], lw = variants[q][2])
        ax.set_xlabel(r"Time")
        ax.set_xlim(xlims[0])
        ax.set_xticks(np.arange(0, xlims[0][1] + xlims[1], xlims[1]))
        ax.set_ylabel(r"$\langle S_x(t) S_y(0) \rangle$",
                      rotation = 270, labelpad = 15)
        ax.yaxis.set_label_position("right")
        ax.set_ylim(-1.05, 1.05)
        ax.set_yticks(np.arange(-1.0, 1.5, .5))
        plt.legend(mode = "expand",     bbox_to_anchor = (0, 1.02, 1, 0.2),
                   loc  = "lower left", borderaxespad  = 0, ncol = 4)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure()
        ax = fig.add_subplot(111)
        for n in names:
            p, q = names[names.index(n) % 2], names[2 + names.index(n) % 2]
            _, _, _, _, _, w, Cw, _, _ = results[n]
            ax.plot(w, Cw.real,
                    color = variants[n][0], ls = variants[n][1], 
                    alpha = variants[p][3], lw = variants[p][2],
                    label = r"\ttfamily " + n.upper())
            ax.plot(w, Cw.imag,
                    color = variants[n][0], ls = variants[n][1],
                    alpha = variants[q][3], lw = variants[q][2])
        # ax.axvline(absbias, color = 'k', ls = '--', lw = 1)
        # ax.set_xlim(absbias - absradius, absbias + absradius)
        ax.set_xlabel(r"$\omega/\omega_s$")
        ax.set_xlim(-6, 6)
        ax.set_ylabel(r"$S(\omega)$",
                      rotation = 270, labelpad = 15)
        ax.yaxis.set_label_position("right")
        plt.legend(mode = "expand",     bbox_to_anchor = (0, 1.02, 1, 0.2),
                   loc  = "lower left", borderaxespad  = 0, ncol = 4)
        pdf.savefig(fig)
        plt.close(fig)

    # Save to text
    fmt = "%15.6e" * (1 + 2)  # time + real part of each of the 2 states
    dat = np.column_stack((t, pop.real[:, 0], pop.real[:, 1]))
    header = "t"
    for i in range(2):
        header += f" P{i}"
    np.savetxt("pop.dat", dat, fmt = fmt, header = header)
    for n in names:
        save_time_cmplx(results[n][0], results[n][2],
                        "./output/data/" + prefix, "cohe_" + n + ".dat",
                        identifier = "cohe")
        save_time_cmplx(results[n][0], results[n][3],
                        "./output/data/" + prefix, "corr_" + n + ".dat",
                        identifier = "⟨μ(t)μ(0)⟩")
        save_time_cmplx(results[n][0], results[n][4],
                        "./output/data/" + prefix, "xorr_" + n + ".dat",
                        identifier = "⟨Sx(t)Sy(0)⟩")


# Define the running demo list
VARIANTS = {
    "qhm": ("C3", "-" , 1.5, 1.0),
    "qah": ("C0", "-.", 1.5, 1.0),
    "chm": ("C4", "-",  1.8, 0.5),
    "cah": ("C2", "-.", 1.8, 0.5)
}
RUNLIST = [
    "40-base_line",
    "41-slow_system",
    "42-no_bias",
    "43-fast_bath",
    "44-slow_bath",
    "45-lowT",
    "46-highT",
    "47-weak_coupling",
    "48-strong_coupling"
]
if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix, variants = VARIANTS)

# %%
