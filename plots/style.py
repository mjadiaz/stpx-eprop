"""Shared look of the paper's figures: colours by rule, fonts, small helpers.

Figures are drawn at 1 mm per point of the paper's layout and saved as SVG and PNG.
"""
import functools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

FIGURES = Path(__file__).resolve().parent.parent / "figures"
MM = 1 / 25.4
FONT = 19
INK, INK2, MUTED, GRID, AXIS, TITLE = "#282b2f", "#4c5259", "#808892", "#dce0e6", "#bbc2ca", "#0a0b0d"
FAC, DEP, CUE = "#eb6834", "#7b4fb0", "#e34948"
CUE_BG, WINDOW_BG = "#f6efe0", "#e8eef7"
DIVERGING = LinearSegmentedColormap.from_list(
    "bluered", ["#104281", "#3987e5", "#9ec5f4", "#edeff2", "#f4a9a8", "#e34948", "#9e2423"])

# One colour, label and drawing order per rule (rule names as in the configs). Colour codes locality: the local
# rules are the brightest (STPx e-prop orange, e-prop blue), the rules that need the readout weights or the weights
# of other neurons are darker, BPTT is black.
COLOR = {"bptt": INK, "bptt_no_b2": INK, "stpx_eprop": "#eb6834", "eprop": "#2a78d6", "stpx_eprop_b_delta": "#9a3a0e",
         "symmetric_eprop": "#17498d", "eprop_b_delta": "#0b2748"}
LABEL = {"bptt": "BPTT", "bptt_no_b2": "BPTT without (b2)", "stpx_eprop": "STPx e-prop", "eprop": "e-prop",
         "stpx_eprop_b_delta": r"STPx e-prop + $b_j\,\delta$", "symmetric_eprop": "symmetric e-prop",
         "eprop_b_delta": r"e-prop + $b_j\,\delta$"}
ZORDER = {"bptt": 2, "bptt_no_b2": 2.5, "symmetric_eprop": 3, "eprop": 3.2, "eprop_b_delta": 3.4,
          "stpx_eprop_b_delta": 4, "stpx_eprop": 6}
LOCAL = ("stpx_eprop", "eprop")

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "DejaVu Sans"], "font.size": FONT, "axes.labelsize": FONT,
    "axes.titlesize": FONT, "xtick.labelsize": FONT - 2, "ytick.labelsize": FONT - 2, "legend.fontsize": FONT - 2,
    "axes.linewidth": 1.2, "lines.linewidth": 3.0, "svg.fonttype": "path", "axes.titleweight": "normal",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "axes.titlecolor": TITLE, "text.color": TITLE})

# Schematic panels: tight, thin dark axes, larger text.
LABEL_PT, TICK_PT = 21, 19
SCHEMATIC = {"font.size": LABEL_PT, "axes.labelsize": LABEL_PT, "axes.titlesize": LABEL_PT,
             "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": TICK_PT,
             "axes.linewidth": 1.4, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
             "xtick.major.size": 5, "ytick.major.size": 5, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
             "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 2.0}


def schematic(fn):
    """Draws a panel with the schematic look."""
    @functools.wraps(fn)
    def draw(*args, **kwargs):
        with plt.rc_context(SCHEMATIC):
            return fn(*args, **kwargs)
    return draw


def axes(ax, grid="y"):
    ax.tick_params(length=5, width=1.2)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    return ax


def band(ax, x, values, rule, lw=4.6):
    """Mean over seeds with a band of one standard error; values is (seeds, len(x))."""
    m, se = values.mean(0), values.std(0, ddof=1) / np.sqrt(len(values))
    ax.fill_between(x, m - se, m + se, color=COLOR[rule], alpha=0.18, lw=0, zorder=ZORDER[rule] - 0.5)
    ax.plot(x, m, color=COLOR[rule], lw=lw, label=LABEL[rule], zorder=ZORDER[rule])


def locality_legend(ax, handles, local_y=1.0, nonlocal_y=0.62, extra=(), **kw):
    """Legend of rule handles {rule: handle} in an empty axes, grouped as Local and Non-local.

    extra: ((rule it follows, handle, label), ...) entries inserted after a rule.
    """
    ax.axis("off")
    kw = {**dict(handlelength=1.5, fontsize=FONT - 3, borderaxespad=0, alignment="left", title_fontsize=FONT - 2,
                 labelspacing=0.35, handletextpad=0.6), **kw}
    groups = (("Local", [r for r in handles if r in LOCAL], local_y),
              ("Non-local", [r for r in handles if r not in LOCAL], nonlocal_y))
    for title, rules, y in groups:
        hs, ls = [], []
        for r in rules:
            hs.append(handles[r]); ls.append(LABEL[r])
            for after, h, label in extra:
                if after == r:
                    hs.append(h); ls.append(label)
        ax.add_artist(ax.legend(hs, ls, title=title, loc="upper left", bbox_to_anchor=(0.02, y), **kw))


def per_100_updates(acc):
    """(seeds, updates) -> the update at the centre of each window of 100 and the window means."""
    y = acc.reshape(acc.shape[0], -1, 100).mean(2)
    return 50 + 100 * np.arange(y.shape[1]), y


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.svg")
    fig.savefig(FIGURES / f"{name}.png", dpi=60)
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.svg")
