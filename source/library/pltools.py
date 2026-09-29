import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from typing import TypeAlias
matplotlib.rcParams.update({
    "font.size": 15, "text.usetex": True,
    "text.latex.preamble": r'''\usepackage{physics3}
                               \usephxmodu{ab.braket, operator}
                               \usepackage[mono = false]{libertine}
                               \usepackage{libertinust1math}''',
    "lines.solid_capstyle":  "round",
    "lines.dash_capstyle":   "round",
})
PlotLine: TypeAlias = (
    tuple[np.ndarray, np.ndarray, str, str, float, float, str]
  | tuple[np.ndarray, np.ndarray, str, str, float, float, list[float], str]
)


def parse_xlims(raw_xlims, reorder: bool = True):
    """Normalize YAML ``xlims`` into ``[[x_lo, x_hi], x_step, ...]``.

    When ``reorder`` is true and two windows are given, the two groups are
    swapped so that ``xlims[0]`` is the larger (later) window, i.e.
    ``xlims[0][1]`` is the maximum time (used for the calculation range).
    """
    xlims = [tuple(x) if isinstance(x, list) else x for x in raw_xlims]
    if reorder and len(xlims) == 4:
        xlims = [xlims[2], xlims[3], xlims[0], xlims[1]]
    return xlims


class GridPlt:
    @staticmethod
    def _new_grid(gridspec_kw: dict):
        return plt.subplots(2, 2, sharey = 'row', sharex = 'col',
                            gridspec_kw  = gridspec_kw)

    @staticmethod
    def _style_axes(ax) -> None:
        ax.ticklabel_format(style = 'sci', scilimits   = (-2, 2),
                            axis  = 'y',   useMathText = True)
        ax.axhline(0, color = 'k', ls = '--', lw = 1)

    @staticmethod
    def _plot_lines(ax, lines: list[PlotLine], take_real: bool) -> None:
        for line in lines:
            x, y, color, ls, lw, alpha = line[:6]
            label = line[7] if len(line) > 7 else line[6]
            data_part = y.real if take_real else y.imag
            ax.plot(x,  data_part, ls = ls, label = label,
                    color = color, lw = lw, alpha = alpha)

    @staticmethod
    def _group_ylim(lines: list[PlotLine]) -> list[float] | None:
        for line in lines:
            if len(line) > 7:
                return line[6]
        return None

    @staticmethod
    def _normalize(ax, ylim: list[float] | None = None) -> None:
        if ylim is None:
            return
        lo, hi, n = ylim
        step = (hi - lo) / n
        pad  = 0.025 * (hi - lo)
        ax.set_yticks(np.arange(lo, hi + step, step))
        ax.set_ylim(lo - pad, hi + pad)

    @staticmethod
    def _align_corner_badges(fig, badges) -> None:
        if not badges:
            return
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for txt, ax, corner in badges:
            patch = txt.get_bbox_patch()
            if patch is not None:
                p_ext = patch.get_window_extent(renderer)
                a_ext = ax.get_window_extent()
                mx, my = 0.025 * a_ext.width, 0.025 * a_ext.height
                if   corner == 'SE':
                    dx, dy = (a_ext.x1 - mx) - p_ext.x1, (a_ext.y0 + my) - p_ext.y0
                elif corner == 'SW':
                    dx, dy = (a_ext.x0 + mx) - p_ext.x0, (a_ext.y0 + my) - p_ext.y0
                elif corner == 'NE':
                    dx, dy = (a_ext.x1 - mx) - p_ext.x1, (a_ext.y1 - my) - p_ext.y1
                else:  # NW
                    dx, dy = (a_ext.x0 + mx) - p_ext.x0, (a_ext.y1 - my) - p_ext.y1
                x, y = txt.get_position()
                txt.set_position((x + dx / a_ext.width, y + dy / a_ext.height))

    @staticmethod
    def _finalize(fig, axs, supxlabel: str,
                  pdf: PdfPages | None, close_fig: bool) -> None:
        fig.supxlabel(supxlabel, y = 0)
        fig.align_ylabels()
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
        if pdf is not None:
            pdf.savefig(fig)
        if close_fig:
            plt.close(fig)

    @staticmethod
    def reim4gridplt(
        biylabel: list[str],
        supxlabel: str,
        xlims: list[tuple[float, float] | float],
        plot_data: list[list[PlotLine]],
        pdf: PdfPages | None = None,
        close_fig: bool = True,
    ) -> tuple:
        """Plot the real/imaginary parts for one or more quantities.

        The figure layout is selected by the shape of ``xlims``:
          - 2 entries ``[[x_min, x_max], x_step]``: one single-window figure
            with a 2x2 grid (rows = Re/Im) for all quantities; returns
            ``(fig, axs)``.
          - 4 entries ``[[x_lo, x_hi], step_lo, [x_lo2, x_hi2], step_hi2]``,
            given in calculation order (larger window first): one two-window
            figure per quantity in ``plot_data`` (rows = Re/Im, cols = the two
            time windows, displayed earlier-left/later-right); returns
            ``(figs, axss)``.
        """
        if len(xlims) not in (2, 4):
            raise ValueError(
                f"xlims must have 2 (single-window) or 4 (two-window) entries, "
                f"got {len(xlims)}")
        two_windows = (len(xlims) == 4)
        if not two_windows:
            # 1. Unpack xlims cleanly
            (x_min, x_max), x_step = xlims
            xticks = np.arange(x_min, x_max + (x_max - x_min) / x_step,
                              (x_max - x_min) / x_step)
            fig, axs = GridPlt._new_grid(
                {'wspace': 0.1, 'hspace': 0.2, 'width_ratios': [1, 1]}
            )
            # 2. Iterate directly over rows and columns
            badges = []
            for row in range(2):
                for col in range(2):
                    ax = axs[row, col]
                    # Parametric Title Positioning
                    title_text = r'$\Re$'        if col == 0 else r'$\Im$'
                    x_pos, ha = (0.96, 'right')  if col == 0 else (0.04, 'left')
                    y_pos, va = (0.00, 'bottom') if row == 0 else (0.88, 'top')
                    corner = ('SE' if col == 0 else 'SW') if row == 0 \
                        else ('NE' if col == 0 else 'NW')
                    ax.set_title(title_text, x = x_pos, ha = ha,
                                             y = y_pos, va = va,
                                 bbox = dict(boxstyle   = "round, pad = .20",
                                             facecolor  = "gray", alpha = .25))
                    badges.append((ax.title, ax, corner))
                    # Axis Limits & Formatting
                    ax.set_xlim(x_min, x_max)
                    ax.set_xticks(xticks)
                    ax.xaxis.set_tick_params(labelbottom = True)
                    GridPlt._style_axes(ax)
                    # Plot lines for the current row
                    GridPlt._plot_lines(ax, plot_data[row], col == 0)
                    # Left vs Right column formatting
                    if col != 0:
                    # else:
                        ax.set_ylabel(biylabel[row],
                                      rotation = 270, labelpad = 15)
                        ax.yaxis.set_label_position("right")
                        ax.tick_params(left = False)
                # Normalize
                GridPlt._normalize(ax, GridPlt._group_ylim(plot_data[row]))
            # 3. Figure-level adjustments, legend, save, and close
            GridPlt._align_corner_badges(fig, badges)
            GridPlt._finalize(fig, axs, supxlabel, pdf, close_fig)
            return fig, axs
        # ``xlims`` arrives in calculation order (larger window first); swap
        # the two windows back so the earlier one is displayed on the left.
        x_lo, s_lo, x_hi, s_hi = xlims[2], xlims[3], xlims[0], xlims[1]
        windows = [x_lo, x_hi]
        xticks = np.concatenate((
            np.arange( x_lo[0],  int(x_lo[1] + 1),
                      (x_lo[1] - x_lo[0])/s_lo),
           -np.arange(-x_hi[1], -int(x_hi[0] - 1),
                      (x_hi[1] - x_hi[0])/s_hi)))
        figs = []
        axss = []
        # Create one two-window 2x2 figure per quantity (one pdf page each)
        for q, lines in enumerate(plot_data):
            ylim = GridPlt._group_ylim(lines)
            fig, axs = GridPlt._new_grid(
                {'wspace': .05, 'hspace': 0, 'width_ratios': [3, 2]}
            )
            # Strip the outer "$...$" wrapper to rebuild Re/Im labels
            body = biylabel[q][1:-1] \
                if biylabel[q].startswith('$') else biylabel[q]
            # 2. Iterate directly over rows and columns
            for row in range(2):
                for col in range(2):
                    ax = axs[row, col]
                    # Axis Limits & Formatting
                    GridPlt._style_axes(ax)
                    # Plot lines for the current row
                    GridPlt._plot_lines(ax, lines, row == 0)
                    ax.set_xticks(xticks)
                    ax.set_xlim(windows[col])
                    # Left vs Right column formatting
                    if col == 0:
                        sign = r'\Re' if row == 0 else r'\Im'
                    else:
                        ax.set_ylabel('$' + sign + '[' + body + ']$',
                                      rotation = 270, labelpad = 18)
                        ax.yaxis.set_label_position("right")
                        ax.tick_params(left = False)
                if ylim is not None:
                    GridPlt._normalize(ax, ylim)
            # Normalize
            if ylim is None:
                GridPlt._normalize(ax)
            # 3. Figure-level adjustments, legend, save, and close
            GridPlt._finalize(fig, axs, supxlabel, pdf, close_fig)
            figs.append(fig)
            axss.append(axs)
        return figs, axss
