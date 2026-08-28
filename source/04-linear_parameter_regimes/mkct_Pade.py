# %%
# 1. Requirements
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import yaml, os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from pade_mkct.solver import MKCT_solver
from pade_mkct.runner import do_fft, save_time_cmplx
from pltools import GridPlt


def main(prefix: str, variants: np.array):
    # 2. Loading parameters and data
    with open(os.path.join("./config/", prefix + ".yaml"), "r") as f:
        params    = yaml.safe_load(f)
        quadratic = params["quadratic"]
        rescale   = params["scale"]
        ws        = params["ws"]
        pade_m    = params["Pade_m"]
        pade_n    = params["Pade_n"]
        raw_xlims = params["xlims"]
        xlims     = [tuple(x) if isinstance(x, list) else x for x in raw_xlims]
        absradius = params["absradius"]
        absbias   = params["absbias"]
    Omegas = {}
    for name in list(variants):
        re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                            "corr_moments_" + name + ".dat", unpack = True)
        Omegas[name] = re + 1j * im


    # 3. Calculation
    ## Correlation Functions, Memory Kernels, and Absorption Lineshape
    results = {}
    for name in list(variants):
        solver = MKCT_solver.init(Omegas[name], rescale = rescale)
        t, C = solver.solve_pade(
            tf           = 10 * xlims[0][1],
            dt           = 1e-3,
            kernel_order = 1,
            pade_order   = (pade_m, pade_n),
            conv_domain  = 'frequency')
        K1 = solver.K1t
        w, Cw = do_fft(t, C, C.size * 10, inversew = quadratic)
        results[name] = (t, C, K1, w, Cw)


    # 4. Plotting
    # Pade: Quantum vs. Classical
    with PdfPages("./output/figures/MKCT@" + prefix + ".pdf") as pdf:
        # Figure 1 & 2. Memory Kernel & Autocorrelation Function
        GridPlt.reim4gridplt(
            biylabel  = [r"$K_1(t)/K_1(0)$", r"$C_{\mu\mu}(t)/C_{\mu\mu}(0)$"],
            supxlabel = "Time",
            xlims     = xlims,
            cut       = False,
            plot_data = [
                [(results[n][0], results[n][2], variants[n][0], variants[n][1],
                  r"\ttfamily " + n.upper()) for n in variants],
                [(results[n][0], results[n][1], variants[n][0], variants[n][1],
                  r"\ttfamily " + n.upper()) for n in variants]],
            pdf = pdf, close_fig = True
        )
        # Figure 3. Absorption Lineshape Function
        fig = plt.figure()
        ax = fig.add_subplot(111)
        for n in list(variants):
            t, C, K1, w, Cw = results[n]
            ax.plot(w - ws, Cw.real,
                    color = variants[n][0], ls = variants[n][1],
                    label = r"\ttfamily " + n.upper())
        ax.axvline(absbias, color = 'k', ls = '--', lw = 1)
        ax.set_xlim(absbias - absradius, absbias + absradius)
        ax.set_xlabel(r"$\omega - \omega_s$")
        ax.set_ylabel(r"$I(\omega)$ (arb. units)")
        ax.legend(loc = 1)
        pdf.savefig(fig)
        plt.close(fig)

    # Save the results for final production plots
    for n in list(variants):
        t, C, K1, _, _ = results[n]
        save_time_cmplx(t, K1 / rescale**2,
                        "./output/data/" + prefix, "K1_" + n + ".dat",
                        identifier = "K1_" + n + "(t)")
        save_time_cmplx(t, C,
                        "./output/data/" + prefix, "C_" + n + ".dat",
                        identifier = "C_"  + n + "(t)")


VARIANTS = {
    "qhm": ("C4", "-"),
    "chm": ("C0", "-"),
    "qah": ("C2", "-."),
    "cah": ("C3", "-.")
}
RUNLIST  = [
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
