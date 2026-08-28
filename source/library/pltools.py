import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({
    'font.size': 14, "text.usetex": True,
    "text.latex.preamble": r'''\usepackage{physics3}
                               \usephxmodu{ab.braket, operator}
                               \usepackage[mono = false]{libertine}
                               \usepackage{libertinust1math}'''
})
from typing import TypeAlias
PlotLine: TypeAlias = tuple[np.ndarray, np.ndarray, str, str, str]


class GridPlt:
    @staticmethod
    def reim4gridplt(
        biylabel: list[str],
        supxlabel: str,
        xlims: list[tuple[float, float] | float],
        plot_data: list[list[PlotLine]],
        pdf: PdfPages | None = None,
        close_fig: bool = True,
        cut: bool = False
    ) -> tuple:
        if not cut:
            # 1. Unpack xlims cleanly
            (x_min, x_max), x_step = xlims
            xticks = np.arange(x_min, x_max + x_step / 2, x_step)
            fig, axs = plt.subplots(
                2, 2, sharey = 'row', sharex = 'col',
                gridspec_kw = {'wspace': 0.1, 'hspace': 0.2,
                               'width_ratios': [1, 1]}
            )
            # 2. Iterate directly over rows and columns
            for row in range(2):
                for col in range(2):
                    ax = axs[row, col]
                    # Parametric Title Positioning
                    title_text = r'$\Re$'        if col == 0 else r'$\Im$'
                    x_pos, ha = (0.96, 'right')  if col == 0 else (0.04, 'left')
                    y_pos, va = (0.00, 'bottom') if row == 0 else (0.88, 'top')
                    ax.set_title(title_text, x  = x_pos, y  = y_pos,
                                             ha = ha,    va = va)
                    # Axis Limits & Formatting
                    ax.set_xlim(x_min, x_max)
                    ax.set_xticks(xticks)
                    ax.xaxis.set_tick_params(labelbottom = True)
                    ax.ticklabel_format(style = 'sci', scilimits   = (-2, 2),
                                        axis  = 'y',   useMathText = True)
                    ax.axhline(0, color = 'k', ls = '--', lw = 1)
                    # Plot lines for the current row
                    for x, y, color, ls, label in plot_data[row]:
                        data_part = y.real if col == 0 else y.imag
                        ax.plot(x, data_part, color = color, ls = ls,
                                label = label)
                    # Left vs Right column formatting
                    if col != 0:
                    # else:
                        ax.set_ylabel(biylabel[row],
                                      rotation = 270, labelpad = 15)
                        ax.yaxis.set_label_position("right")
                        ax.tick_params(left = False)
                # Normalize
                if row == 1:
                    ax.set_ylim(-1.05, 1.05)
                    ax.set_yticks(np.arange(-1.0, 1.5, .5))
            # 3. Figure-level adjustments
            fig.supxlabel(supxlabel, y = 0)
            fig.align_ylabels()
            # 4. Row-spanning legends on top of the page
            handles, labels = axs[0, 0].get_legend_handles_labels()
            pos0 = axs[0, 0].get_position()
            pos1 = axs[0, 1].get_position()
            x0 = min(pos0.x0, pos1.x0)
            x1 = max(pos0.x1, pos1.x1)
            y1 = max(pos0.y1, pos1.y1)
            y_off = 0.02 * (plt.rcParams["figure.subplot.top"] -
                            plt.rcParams["figure.subplot.bottom"])
            fig.legend(handles, labels, loc = 'lower left',
                        mode = 'expand', borderaxespad = 0,
                        ncol = len(labels),
                        bbox_to_anchor = (x0, y1 + y_off, x1 - x0, 0.2))
            # 5. Save if `pdf` handle is passed
            if pdf is not None:
                pdf.savefig(fig)
            # 6. Close figure memory if requested
            if close_fig:
                plt.close(fig)
            return fig, axs
        # 1. Unpack xlims cleanly
        xticks = np.concatenate((
            np.arange( xlims[0][0],  int(xlims[0][1] + 1),
                      (xlims[0][1] - xlims[0][0])/xlims[1]),
           -np.arange(-xlims[2][1], -int(xlims[2][0] - 1),
                      (xlims[2][1] - xlims[2][0])/xlims[3])))
        figs = []
        axss = []
        # Create one 2x2 cut figure per quantity (one pdf page each)
        for q, lines in enumerate(plot_data):
            fig, axs = plt.subplots(
                2, 2, sharey = 'row', sharex = 'col',
                gridspec_kw = {'wspace': .05, 'hspace': 0,
                               'width_ratios': [3, 2]}
            )
            # Strip the outer "$...$" wrapper to rebuild Re/Im labels
            body = biylabel[q][1:-1] \
                if biylabel[q].startswith('$') else biylabel[q]
            # 2. Iterate directly over rows and columns
            for row in range(2):
                for col in range(2):
                    ax = axs[row, col]
                    # Axis Limits & Formatting
                    ax.ticklabel_format(style = 'sci', axis = 'y',
                                        scilimits = (-2, 2), useMathText = True)
                    ax.axhline(0, color = 'k', ls = '--', lw = 1)
                    # Plot lines for the current row
                    for x, y, color, ls, label in lines:
                        data_part = y.real if row == 0 else y.imag
                        ax.plot(x, data_part, color = color, ls = ls,
                                label = label)
                    ax.set_xticks(xticks)
                    ax.set_xlim(xlims[2 * col])
                    # Left vs Right column formatting
                    if col == 0:
                        sign = r'\Re' if row == 0 else r'\Im'
                    else:
                        ax.set_ylabel('$' + sign + '[' + body + ']$',
                                      rotation = 270, labelpad = 18)
                        ax.yaxis.set_label_position("right")
                        ax.tick_params(left = False)
            # Normalize
            if q == 1:
                ax.set_ylim(-1.05, 1.05)
                ax.set_yticks(np.arange(-1.0, 1.5, .5))
            # 3. Figure-level adjustments
            fig.supxlabel(supxlabel, y = 0)
            fig.align_ylabels()
            # 4. Row-spanning legend on top of the first row
            handles, labels = axs[0, 0].get_legend_handles_labels()
            pos0 = axs[0, 0].get_position()
            pos1 = axs[0, 1].get_position()
            x0 = min(pos0.x0, pos1.x0)
            x1 = max(pos0.x1, pos1.x1)
            y1 = max(pos0.y1, pos1.y1)
            y_off = 0.02 * (plt.rcParams["figure.subplot.top"] -
                            plt.rcParams["figure.subplot.bottom"])
            fig.legend(handles, labels, loc = 'lower left',
                        mode = 'expand', borderaxespad = 0,
                        ncol = len(labels),
                        bbox_to_anchor = (x0, y1 + y_off, x1 - x0, 0.2))
            # 5. Save if `pdf` handle is passed
            if pdf is not None:
                pdf.savefig(fig)
            # 6. Close figure memory if requested
            if close_fig:
                plt.close(fig)
            figs.append(fig)
            axss.append(axs)
        return figs, axss
