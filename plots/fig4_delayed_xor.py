"""Fig. 4: delayed XOR.

    python plots/fig4_delayed_xor.py     # needs data/runs/delayed_xor, delayed_xor_adaptive, delayed_xor_extra

Panels: (a) one trial, (b) training accuracy in the four STP networks and with adaptive
neurons. Dashed: STPx e-prop + b_j delta with path (b1) added.
"""
import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style as S
from fig2_delayed_association import draw_trial
from stpx import experiment, tasks

RULES = ("eprop", "symmetric_eprop", "stpx_eprop_b_delta", "stpx_eprop", "bptt")
DASH = (0, (2.4, 1.5))


@S.schematic
def trial():
    """(a) One trial with cue 1 on group A and cue 2 on group B (target +1)."""
    task = tasks.make_task({"name": "delayed_xor"})
    X, _, _, label = tasks.sample(task, jax.random.PRNGKey(3), 16)
    X, label = np.asarray(X), np.asarray(label)
    g, h = task.group, task.group // 2
    t = np.arange(X.shape[1]) * 10.0 - task.t0_ms + 5.0
    n_cue = X[:, (t > 0) & (t < task.cue_ms)].sum(1)
    pick = np.argmax(n_cue[:, :h].sum(1) + n_cue[:, g + h:2 * g].sum(1) - n_cue[:, h:g + h].sum(1))
    assert label[pick] > 0
    blocks = [min(ch // h, 4) for ch in range(task.n_in)]
    draw_trial(task, X[pick], blocks, ["A$_1$", "A$_2$", "B$_1$", "B$_2$", "noise"],
               (S.CUE, S.CUE, S.INK2, S.INK2, S.MUTED),
               "two cues, 80 Hz:\ncue 1 on A$_1$ or B$_1$,\ncue 2 on A$_2$ or B$_2$", "recall, 50 Hz:\nall cue channels",
               ((1, S.CUE, "-", "different groups (A$_1$B$_2$, B$_1$A$_2$): +1"),
                (-1, S.INK2, (0, (3, 1.5)), "same group (A$_1$A$_2$, B$_1$B$_2$): −1")),
               "fig4a_trial", height=150, ratio=3.6, headroom=9.6)


def learning_curves():
    """(b) Training accuracy per network, mean and s.e. over seeds; the legend in the last slot."""
    panels = (("facilitation", "facilitation,\nevery neuron"), ("facilitation_half", "facilitation,\nhalf"),
              ("depression", "depression,\nevery neuron"), ("depression_half", "depression,\nhalf"),
              (None, "adaptive (half),\nstatic synapses"))
    fig, grid = plt.subplots(2, 3, figsize=(222 * S.MM, 166 * S.MM), sharex=True, sharey=True, layout="constrained")
    axs, slot = grid.ravel()[:5], grid[1, 2]
    for ax, (net, title) in zip(axs, panels):
        S.axes(ax)
        ax.axhline(0.5, color=S.AXIS, lw=1.4, ls=":", zorder=0)
        for rule in RULES:
            if net is None and rule.startswith("stpx"):
                continue
            stored = experiment.load("delayed_xor", f"{net}_{rule}") if net else experiment.load("delayed_xor_adaptive", rule)
            S.band(ax, *S.per_100_updates(stored["acc"]), rule)
        if net == "facilitation":       # the rule with the exact b_j, path (b1) added (Section IV-C)
            x, y = S.per_100_updates(experiment.load("delayed_xor_extra", "stpx_eprop_b_delta_b1")["acc"])
            ax.plot(x, y.mean(0), color=S.COLOR["stpx_eprop_b_delta"], lw=4.6, ls=DASH,
                    zorder=S.ZORDER["stpx_eprop_b_delta"] + 0.5)
        ax.set_title(title, fontsize=S.FONT - 2, color=S.INK2, loc="center", pad=8, linespacing=1.15)
        ax.set_xlim(0, 10000)
        ax.set_xticks([0, 5000, 10000], ["0", "5", "10"])
    axs[0].set_ylim(0.45, 1.0)
    axs[0].set_ylabel("training accuracy")
    axs[3].set_ylabel("training accuracy")
    axs[4].set_xlabel("update (thousands)")
    axs[2].tick_params(labelbottom=True)                 # no panel under it
    order = ("stpx_eprop", "eprop", "stpx_eprop_b_delta", "symmetric_eprop", "bptt")
    S.locality_legend(slot, {r: Line2D([], [], color=S.COLOR[r], lw=4.6) for r in order}, local_y=1.14, nonlocal_y=0.66,
                      extra=(("stpx_eprop_b_delta", Line2D([], [], color=S.COLOR["stpx_eprop_b_delta"], lw=4.6, ls=DASH),
                              "   + path (b1)"),))
    S.save(fig, "fig4b_learning_curves")


if __name__ == "__main__":
    trial()
    learning_curves()
