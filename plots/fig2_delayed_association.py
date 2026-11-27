"""Fig. 2: delayed association.

    python plots/fig2_delayed_association.py        # needs data/runs/delayed_association

Panels: (a) one trial, (b) input weights with the random and the matched initialization,
(c) training accuracy over the feedback weights b_j.
"""
import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style as S
from stpx import experiment, tasks

EXPERIMENT = "delayed_association"
STARTS = (("random", "random init."), ("matched", "matched init."))


def draw_trial(task, X, blocks, labels, colors, cue_text, recall_text, targets, name, height, ratio, headroom):
    """Input raster of one trial over its target; shared by Fig. 2a and Fig. 4a."""
    g, n_in, dt = task.group, task.n_in, 10.0
    t = np.arange(X.shape[0]) * dt - task.t0_ms + dt / 2
    rec, win = task.delay_ms, task.window_ms
    gap, half = 0.8, 0.33
    row = lambda ch: n_in - 1 - ch + gap * (len(blocks) - 1 - blocks[ch])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(208 * S.MM, height * S.MM), sharex=True, layout="constrained",
                                 gridspec_kw=dict(height_ratios=[ratio, 1]))
    for a in (ax, bx):
        a.axvspan(0, task.cue_ms, color=S.CUE_BG, lw=0, zorder=0)
        a.axvspan(rec, rec + win, color=S.WINDOW_BG, lw=0, zorder=0)
    channel_color = [S.CUE] * g + [S.INK2] * g + ["#b0b8c1"] * (n_in - 2 * g)
    for ch in range(n_in):
        ax.vlines(t[X[:, ch] > 0], row(ch) - half, row(ch) + half, color=channel_color[ch], lw=3.0)
    top = row(0) + half
    ax.set_ylim(row(n_in - 1) - 0.8, top + headroom)
    ax.set_yticks([np.mean([row(c) for c in range(n_in) if blocks[c] == k]) for k in range(len(labels))], labels)
    for lb, cl in zip(ax.get_yticklabels(), colors):
        lb.set_color(cl)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ya = top + 0.9
    ax.annotate("", (0, ya), (rec, ya), arrowprops=dict(arrowstyle="<->", color=S.INK2, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text(rec / 2, ya + 0.35, "delay 800 ms", ha="center", va="bottom", fontsize=S.TICK_PT, color=S.INK2)
    lift = 1.1 if headroom < 8 else 2.6
    ax.text(-4, ya + lift, cue_text, ha="left", va="bottom", fontsize=S.TICK_PT, color="#8a6a1f", linespacing=1.15)
    ax.text(rec + win, ya + lift, recall_text, ha="right", va="bottom", fontsize=S.TICK_PT, color="#36577f",
            linespacing=1.15, multialignment="right")
    bx.plot([-task.t0_ms, rec], [0, 0], color=S.AXIS, lw=1.4, ls=":")
    for v, c, ls, text in targets:
        bx.plot([rec, rec + win], [v, v], color=c, lw=3.4, ls=ls, solid_capstyle="butt")
        bx.annotate(text, (rec, v), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=S.TICK_PT, color=c)
    bx.set_xlim(-task.t0_ms, rec + win)
    bx.set_xticks([-200, 0, 200, 400, 600, 800])
    bx.set_ylim(-1.5, 1.5)
    bx.set_yticks([-1, 0, 1])
    bx.set_ylabel("target")
    bx.set_xlabel("time from cue onset (ms)")
    S.save(fig, name)


@S.schematic
def trial():
    """(a) Input spikes and target of one cue-A trial."""
    task = tasks.make_task({"name": "delayed_association"})
    X, _, _, label = tasks.sample(task, jax.random.PRNGKey(3), 2)
    X = np.asarray(X[int(np.argmax(np.asarray(label) > 0))])
    blocks = [min(ch // task.group, 2) for ch in range(task.n_in)]
    draw_trial(task, X, blocks, ["group A", "group B", "noise"], (S.CUE, S.INK2, S.MUTED),
               "cue, 80 Hz:\ngroup A or B", "recall, 50 Hz:\nboth groups",
               ((1, S.CUE, "-", "cue A: +1"), (-1, S.INK2, (0, (3, 1.5)), "cue B: −1")),
               "fig2a_trial", height=128, ratio=2.9, headroom=6.0)


@S.schematic
def input_weights(show=20):
    """(b) Input weights from the cue groups in one network with the random and the matched initialization."""
    g = tasks.make_task({"name": "delayed_association"}).group
    start = lambda s: experiment.load(EXPERIMENT, f"{s}_bptt", seeds=[0])["init_Win"][0][:show, :2 * g]
    relation = {"random": r"$W^{\mathrm{in}}_A \neq W^{\mathrm{in}}_B$", "matched": r"$W^{\mathrm{in}}_A = W^{\mathrm{in}}_B$"}
    panels = [(s, start(s)) for s in ("random", "matched")]
    lim = np.abs(panels[0][1]).max()
    cell, gap, y0 = 4.2, 11, 21
    mw = 2 * g * cell
    w, h = 10 + 2 * mw + gap + 26, 116
    fig = plt.figure(figsize=(w * S.MM, h * S.MM))
    box = lambda x, y, dx, dy: fig.add_axes((x / w, y / h, dx / w, dy / h))     # mm from the bottom left
    for i, (title, m) in enumerate(panels):
        ax = box(10 + i * (mw + gap), y0, mw, show * cell)
        im = ax.pcolormesh(m, cmap=S.DIVERGING, vmin=-lim, vmax=lim, edgecolors="white", linewidth=0.5)
        ax.axvline(g, color="white", lw=2.2)
        ax.set_ylim(show, 0)
        ax.set_xticks([g / 2, 1.5 * g], ["A", "B"], fontsize=S.LABEL_PT)
        for lb, cl in zip(ax.get_xticklabels(), (S.CUE, S.INK2)):
            lb.set_color(cl)
        ax.set_yticks([])
        ax.tick_params(length=0, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, loc="center", fontsize=S.LABEL_PT, color=S.INK, pad=6)
        ax.text(0.5, -0.19, relation[title], transform=ax.transAxes, ha="center", va="top", fontsize=S.TICK_PT - 2,
                color=S.INK2)
        if i == 0:
            ax.set_ylabel(f"neuron ({show} of 100)", fontsize=S.TICK_PT, color=S.INK2, labelpad=4)
    cax = box(10 + 2 * mw + gap + 3.4, y0 + show * cell / 2 - 21, 3, 42)
    cb = fig.colorbar(im, cax=cax, ticks=[-4, 0, 4])
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=S.TICK_PT, length=0, pad=2)
    cb.set_label("input weight", fontsize=S.TICK_PT, color=S.INK2, labelpad=6)
    S.save(fig, "fig2b_input_weights")


def _feedback_weights(stored):
    """b_j = sum_k W_kj W_k^out of the first seed at every snapshot and at the end, (records + 1, n)."""
    W = np.concatenate([stored["snapshot_W"][0], stored["final_W"][0][None]])
    Wout = np.concatenate([stored["snapshot_Wout"][0], stored["final_Wout"][0][None]])
    return np.einsum("rkj,rk->rj", W * (1 - np.eye(W.shape[-1])), Wout)


def learning():
    """(c) Training accuracy (top) over the feedback weights b_j of one network (bottom)."""
    drawn = ("eprop_b_delta", "eprop", "bptt", "stpx_eprop_b_delta", "symmetric_eprop", "stpx_eprop")
    fig = plt.figure(figsize=(202.5 * S.MM, 121 * S.MM), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=(1.0, 1, 1), height_ratios=(1.12, 1))
    key = fig.add_subplot(gs[:, 0])
    axs = np.array([[fig.add_subplot(gs[r, c + 1]) for c in range(2)] for r in range(2)])
    for c, (start, title) in enumerate(STARTS):
        top, bottom = S.axes(axs[0, c]), S.axes(axs[1, c], grid=None)
        top.axhline(0.5, color=S.AXIS, lw=1.4, ls=":", zorder=0)
        for rule in drawn:
            S.band(top, *S.per_100_updates(experiment.load(EXPERIMENT, f"{start}_{rule}")["acc"]), rule)
        # Feedback weights of the network trained with STPx e-prop + b_j delta (thin) and their r.m.s. rho
        # (thick), rho of symmetric e-prop from the same initial weights, and the fixed gain 16 rho_0 (dashed).
        b = {r: _feedback_weights(experiment.load(EXPERIMENT, f"{start}_{r}", seeds=[0]))
             for r in ("stpx_eprop_b_delta", "symmetric_eprop")}
        updates = np.append(np.arange(len(b["symmetric_eprop"]) - 1) * 100, 3000)
        bottom.plot(updates, b["stpx_eprop_b_delta"], color="#c4cbd4", lw=1.1, alpha=0.75, zorder=1)
        bottom.axhline(0, color=S.AXIS, lw=1.2, zorder=2)
        for rule in ("symmetric_eprop", "stpx_eprop_b_delta"):
            rho = np.sqrt((b[rule] ** 2).mean(1))
            for sign in (1, -1):
                bottom.plot(updates, sign * rho, color=S.COLOR[rule], lw=4.6, zorder=3, solid_capstyle="round")
        gain = 16 * np.sqrt((b["stpx_eprop_b_delta"][0] ** 2).mean())
        for sign in (1, -1):
            bottom.axhline(sign * gain, color=S.COLOR["stpx_eprop"], lw=3.2, ls=(0, (5, 3)), zorder=6)
        top.set_title(title, fontsize=S.FONT - 2, color=S.INK2, loc="center", pad=6)
        top.set_ylim(0.45, 1.0)
        top.set_yticks([0.6, 0.8, 1.0])
        bottom.set_ylim(-5.4, 5.4)
        bottom.set_yticks([-4, 0, 4])
        for ax in (top, bottom):
            ax.set_xlim(0, 3000)
            ax.set_xticks([0, 1000, 2000, 3000], ["0", "1", "2", "3"])
        top.tick_params(labelbottom=False)
        if c:
            top.tick_params(labelleft=False)
            bottom.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("training\naccuracy", linespacing=1.1)
    axs[1, 0].set_ylabel("feedback\nweight $b_j$", linespacing=1.1)
    axs[1, 0].set_xlabel("update (thousands)", x=1.04)
    fig.align_ylabels(axs[:, 0])
    order = ("stpx_eprop", "eprop", "stpx_eprop_b_delta", "eprop_b_delta", "symmetric_eprop", "bptt")
    S.locality_legend(key, {r: Line2D([], [], color=S.COLOR[r], lw=4.6) for r in order}, local_y=1.0, nonlocal_y=0.76)
    key.legend([Line2D([], [], color="#c4cbd4", lw=1.1), Line2D([], [], color=S.INK2, lw=4.6),
                Line2D([], [], color=S.COLOR["stpx_eprop"], lw=3.2, ls=(0, (5, 3)))],
               ["$b_j$ of each neuron", "±ρ (rule's colour)", "±16 ρ$_0$ (fixed gain)"], loc="lower left",
               bbox_to_anchor=(0, 0.06), handlelength=1.5, fontsize=S.FONT - 3, borderaxespad=0, labelspacing=0.35,
               handletextpad=0.6)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.03, hspace=0.04)
    S.save(fig, "fig2c_learning")


if __name__ == "__main__":
    trial()
    input_weights()
    learning()
