# %%
# 1. Requirements
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import yaml, os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../library"))
from pade_mkct.solver  import MKCT_solver
from pade_mkct.runner  import do_fft, save_time_cmplx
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
                        "corr_moments_quantum.dat",   unpack = True)
    Omega_quantum   = re + 1j * im
    re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                        "corr_moments_classical.dat", unpack = True)
    Omega_classical = re + 1j * im
    re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                        "corr_moments_quantah.dat",   unpack = True)
    Omega_quantah   = re + 1j * im
    re, im = np.loadtxt("./output/moments/" + prefix + "/" +
                        "corr_moments_classicah.dat", unpack = True)
    Omega_classicah = re + 1j * im


    # 3. Calculating
    ## 3.1 Correlation Functions
    solver_quantum   = MKCT_solver.init(Omega_quantum,   rescale = rescale)
    solver_classical = MKCT_solver.init(Omega_classical, rescale = rescale)
    solver_quantah   = MKCT_solver.init(Omega_quantah,   rescale = rescale)
    solver_classicah = MKCT_solver.init(Omega_classicah, rescale = rescale)
    t_quantum, C_quantum     = solver_quantum.solve_pade(
        tf           = 8 * xlims[2][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_classical, C_classical = solver_classical.solve_pade(
        tf           = 8 * xlims[2][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_quantah, C_quantah     = solver_quantah.solve_pade(
        tf           = 8 * xlims[2][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    t_classicah, C_classicah = solver_classicah.solve_pade(
        tf           = 8 * xlims[2][1],
        dt           = 1e-3,
        kernel_order = 1,
        pade_order   = (pade_m, pade_n),
        conv_domain  = 'frequency')
    ## 3.2 Memory Kernels
    K1t_quantum   = solver_quantum.K1t
    K1t_classical = solver_classical.K1t
    K1t_quantah   = solver_quantah.K1t
    K1t_classicah = solver_classicah.K1t
    ## 3.3 Absorption Lineshape Functions
    #### Zero padding to imr
    Npad_q  = C_quantum.size   * 10
    Npad_c  = C_classical.size * 10
    Npad_aq = C_quantah.size   * 10
    Npad_ac = C_classicah.size * 10
    w_q, Cw_q   = do_fft(t_quantum,   C_quantum,
                         Npad_q,      inversew = quadratic)
    w_c, Cw_c   = do_fft(t_classical, C_classical,
                         Npad_c,      inversew = quadratic)
    w_aq, Cw_aq = do_fft(t_quantah,   C_quantah,
                         Npad_aq,     inversew = quadratic)
    w_ac, Cw_ac = do_fft(t_classicah, C_classicah,
                         Npad_ac,     inversew = quadratic)


    # 4. Plotting
    # Pade: Quantum vs. Classical
    with PdfPages("./output/figures/MKCT@" + prefix + ".pdf") as pdf:
        # Figure 1. Memory Kernel
        GridPlt.reimgridcutplt(
            biylabel  = [r"$\Re[K_1(t)/K_1(0)]$", r"$\Im[K_1(t)/K_1(0)]$"],
            supxlabel = "Time",
            xlims     = xlims,
            plot_data = [
                (t_quantum,   K1t_quantum,   "C4", "-" , r"\ttfamily QHM"),
                (t_classical, K1t_classical, "C0", "-" , r"\ttfamily CHM"),
                (t_quantah,   K1t_quantah,   "C2", "-.", r"\ttfamily QAH"),
                (t_classicah, K1t_classicah, "C3", "-.", r"\ttfamily CAH")],
            pdf = pdf, close_fig = True
        )
        # Figure 2. Autocorrelation Function
        GridPlt.reimgridcutplt(
            biylabel  = [r"$\Re[C_{\mu\mu}(t)/C_{\mu\mu}(0)]$",
                         r"$\Im[C_{\mu\mu}(t)/C_{\mu\mu}(0)]$"],
            supxlabel = "Time",
            xlims     = xlims,
            plot_data = [
                (t_quantum,   C_quantum,     "C4", "-" , r"\ttfamily QHM"),
                (t_classical, C_classical,   "C0", "-" , r"\ttfamily CHM"),
                (t_quantah,   C_quantah,     "C2", "-.", r"\ttfamily QAH"),
                (t_classicah, C_classicah,   "C3", "-.", r"\ttfamily CAH")],
            pdf = pdf, close_fig = True
        )
        # Figure 3. Absorption Lineshape Function
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot((w_q - ws), Cw_q.real,
                color = 'C4', ls = '-',
                label = r"\ttfamily QHM")
        ax.plot((w_c - ws), Cw_c.real,
                color = 'C0', ls = '-',
                label = r"\ttfamily CHM")
        ax.plot((w_aq - ws), Cw_aq.real,
                color = 'C2', ls = '-.',
                label = r"\ttfamily QAH")
        ax.plot((w_ac - ws), Cw_ac.real,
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
    save_time_cmplx(t_quantum,   K1t_quantum   / rescale**2,
                    "./output/data/" + prefix, "K1t_quantum.dat",
                    identifier = "K1_q(t)")
    save_time_cmplx(t_classical, K1t_classical / rescale**2,
                    "./output/data/" + prefix, "K1t_classical.dat",
                    identifier = "K1_c(t)")
    save_time_cmplx(t_quantah,   K1t_quantah   / rescale**2,
                    "./output/data/" + prefix, "K1t_quantah.dat",
                    identifier = "K1_aq(t)")
    save_time_cmplx(t_classicah, K1t_classicah / rescale**2,
                    "./output/data/" + prefix, "K1t_classicah.dat",
                    identifier = "K1_ac(t)")
    save_time_cmplx(t_quantum,   C_quantum,
                    "./output/data/" + prefix, "C_quantum.dat",
                    identifier = "C_q(t)")
    save_time_cmplx(t_classical, C_classical,
                    "./output/data/" + prefix, "C_classical.dat",
                    identifier = "C_c(t)")
    save_time_cmplx(t_quantah,   C_quantah,
                    "./output/data/" + prefix, "C_quantah.dat",
                    identifier = "C_aq(t)")
    save_time_cmplx(t_classicah, C_classicah,
                    "./output/data/" + prefix, "C_classicah.dat",
                    identifier = "C_ac(t)")


RUNLIST = [
    "01-spin_boson_linear",
    "02-spin_boson_quad",
    "03-spin_boson_linear_quad"
]
if __name__ == "__main__":
    for prefix in RUNLIST:
        main(prefix = prefix)

# %%
