"""Fig. 3: delayed association as a function of network size.

    python plots/fig3_network_size.py     # needs data/results/network_size.json

Held-out test accuracy at 20 to 200 neurons with the random and the matched initialization:
every seed as a dot, the mean over seeds as a line.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style as S
from stpx import experiment

SIZES = np.array([20, 50, 100, 200])
MARKER = {"bptt": "s", "bptt_no_b2": "s", "symmetric_eprop": "o", "eprop": "o", "stpx_eprop_b_delta": "^",
          "stpx_eprop": "D"}
SHIFT = {"symmetric_eprop": 0.88, "eprop": 0.93, "bptt_no_b2": 0.98, "stpx_eprop_b_delta": 1.03, "stpx_eprop": 1.08,
         "bptt": 1.14}          # rules apart on the logarithmic axis
DASH = (0, (2.2, 1.4))


def network_size():
    results = json.loads((experiment.DATA / "results" / "network_size.json").read_text())
    style = lambda rule: dict(color=S.COLOR[rule], lw=3.4, ls=DASH if rule == "bptt_no_b2" else "-",
                              marker=MARKER[rule], ms=9, mec="white", mew=1.2)
    fig, axs = plt.subplots(1, 2, figsize=(222 * S.MM, 136 * S.MM), sharey=True, layout="constrained")
    for ax, (start, title) in zip(axs, (("random", "random init."), ("matched", "matched init."))):
        S.axes(ax)
        ax.axhline(0.5, color=S.AXIS, lw=1.4, ls=":", zorder=0)
        for rule in ("bptt_no_b2", "symmetric_eprop", "eprop", "stpx_eprop_b_delta", "bptt", "stpx_eprop"):
            values = [np.array(results[f"n{n}_{start}_{rule}"]["test_accuracy"]) for n in SIZES]
            x = SIZES * SHIFT[rule]
            for xi, v in zip(x, values):
                ax.plot(np.full(len(v), xi), v, ls="", marker="o", ms=4.5, mfc=S.COLOR[rule], mec="none", alpha=0.28,
                        zorder=S.ZORDER[rule] - 0.3)
            ax.plot(x, [v.mean() for v in values], zorder=S.ZORDER[rule], **style(rule))
        ax.set_xscale("log")
        ax.set_xticks(SIZES, [str(n) for n in SIZES])
        ax.minorticks_off()
        ax.set_xlim(15, 270)
        ax.set_xlabel("neurons")
        ax.set_title(title, fontsize=S.FONT - 2, color=S.INK2, loc="center", pad=6)
    axs[0].set_ylim(0.4, 1.02)
    axs[0].set_yticks([0.4, 0.6, 0.8, 1.0])
    axs[0].set_ylabel("test accuracy")
    kw = dict(handlelength=2.0, fontsize=S.FONT - 3, alignment="left", title_fontsize=S.FONT - 2, labelspacing=0.35,
              handletextpad=0.6, columnspacing=1.4)
    groups = (("Local", ("stpx_eprop", "eprop"), "outside lower left", 1),
              ("Non-local", ("stpx_eprop_b_delta", "symmetric_eprop", "bptt", "bptt_no_b2"), "outside lower right", 2))
    for title, rules, loc, ncol in groups:
        fig.legend([Line2D([], [], **style(r)) for r in rules], [S.LABEL[r] for r in rules], title=title, loc=loc,
                   ncol=ncol, **kw)
    S.save(fig, "fig3_network_size")


if __name__ == "__main__":
    network_size()
