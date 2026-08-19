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


def main(prefix: str):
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
    re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                        "corr_moments_qhm.dat", unpack = True)
    Omega_qhm = re + 1j * im
    re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                        "corr_moments_chm.dat", unpack = True)
    Omega_chm = re + 1j * im
    re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                        "corr_moments_qah.dat", unpack = True)
    Omega_qah = re + 1j * im
    re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                        "corr_moments_cah.dat", unpack = True)
    Omega_cah = re + 1j * im


    # 3. Calculating
    ## 3.1 Correlation Functions
    solver_qhm = MKCT_solver.init(Omega_qhm, rescale = rescale)
    solver_chm = MKCT_solver.init(Omega_chm, rescale = rescale)
    solver_qah = MKCT_solver.init(Omega_qah, rescale = rescale)
    solver_cah = MKCT_solver.init(Omega_cah, rescale = rescale)
    t_qhm, C_qhm = solver_qhm.solve_pade(
        tf           = 4 * xlims[0][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_chm, C_chm = solver_chm.solve_pade(
        tf           = 4 * xlims[0][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_qah, C_qah = solver_qah.solve_pade(
        tf           = 4 * xlims[0][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_cah, C_cah = solver_cah.solve_pade(
        tf           = 4 * xlims[0][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    ## 3.2 Memory Kernels
    K1_qhm = solver_qhm.K1t
    K1_chm = solver_chm.K1t
    K1_qah = solver_qah.K1t
    K1_cah = solver_cah.K1t
    ## 3.3 Absorption Lineshape Functions
    #### Zero padding to imr
    Npad_qhm = C_qhm.size * 10
    Npad_chm = C_chm.size * 10
    Npad_qah = C_qah.size * 10
    Npad_cah = C_cah.size * 10
    w_qhm, Cw_qhm = do_fft(t_qhm, C_qhm, Npad_qhm, inversew = quadratic)
    w_chm, Cw_chm = do_fft(t_chm, C_chm, Npad_chm, inversew = quadratic)
    w_qah, Cw_qah = do_fft(t_qah, C_qah, Npad_qah, inversew = quadratic)
    w_cah, Cw_cah = do_fft(t_cah, C_cah, Npad_cah, inversew = quadratic)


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
               [(t_qhm, K1_qhm, "C4", "-" , r"\ttfamily QHM"),
                (t_chm, K1_chm, "C0", "-" , r"\ttfamily CHM"),
                (t_qah, K1_qah, "C2", "-.", r"\ttfamily QAH"),
                (t_cah, K1_cah, "C3", "-.", r"\ttfamily CAH")],
               [(t_qhm, C_qhm,  "C4", "-" , r"\ttfamily QHM"),
                (t_chm, C_chm,  "C0", "-" , r"\ttfamily CHM"),
                (t_qah, C_qah,  "C2", "-.", r"\ttfamily QAH"),
                (t_cah, C_cah,  "C3", "-.", r"\ttfamily CAH")]],
            pdf = pdf, close_fig = True
        )
        # Figure 3. Absorption Lineshape Function
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(w_qhm - ws, Cw_qhm.real,
                color = 'C4', ls = '-',
                label = r"\ttfamily QHM")
        ax.plot(w_chm - ws, Cw_chm.real,
                color = 'C0', ls = '-',
                label = r"\ttfamily CHM")
        ax.plot(w_qah - ws, Cw_qah.real,
                color = 'C2', ls = '-.',
                label = r"\ttfamily QAH")
        ax.plot(w_cah - ws, Cw_cah.real,
                color = 'C3', ls = '-.',
                label = r"\ttfamily CAH")
        ax.axvline(absbias, color = 'k', ls = '--', lw = 1)
        ax.set_xlim(absbias - absradius, absbias + absradius)
        ax.set_xlabel(r"$\omega - \omega_s$")
        ax.set_ylabel(r"$I(\omega)$ (arb. units)")
        ax.legend(loc = 1)
        pdf.savefig()
        plt.close()

    # Save the results for final production plots
    save_time_cmplx(t_qhm, K1_qhm / rescale**2,
                    "./output/data/" + prefix, "K1_qhm.dat",
                    identifier = "K1_qhm(t)")
    save_time_cmplx(t_chm, K1_chm / rescale**2,
                    "./output/data/" + prefix, "K1_chm.dat",
                    identifier = "K1_chm(t)")
    save_time_cmplx(t_qah, K1_qah / rescale**2,
                    "./output/data/" + prefix, "K1_qah.dat",
                    identifier = "K1_qah(t)")
    save_time_cmplx(t_cah, K1_cah / rescale**2,
                    "./output/data/" + prefix, "K1_cah.dat",
                    identifier = "K1_cah(t)")
    save_time_cmplx(t_qhm, C_qhm,
                    "./output/data/" + prefix, "C_qhm.dat",
                    identifier = "C_qhm(t)")
    save_time_cmplx(t_chm, C_chm,
                    "./output/data/" + prefix, "C_chm.dat",
                    identifier = "C_chm(t)")
    save_time_cmplx(t_qah, C_qah,
                    "./output/data/" + prefix, "C_qah.dat",
                    identifier = "C_qah(t)")
    save_time_cmplx(t_cah, C_cah,
                    "./output/data/" + prefix, "C_cah.dat",
                    identifier = "C_cah(t)")


# Define the running demo list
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
        main(prefix = prefix)

# %%
