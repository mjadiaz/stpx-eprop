"""Fig. 1: the model and the credit paths of a weight.

    python plots/fig1_model.py

Draws the Tsodyks-Markram synapses of panel (a). The network schematic of (a) and the credit
paths of (b) are drawings, stored in plots/static.
"""
import matplotlib.pyplot as plt
import numpy as np

import style as S
from stpx import synapses as SYN


def _tm_trace(U, tau_d, tau_f, spikes_ms, duration_ms=900.0, dt=1.0):
    """State and release of one synapse at 1 ms resolution: (time s, u, x, release per spike)."""
    n, u, x = int(duration_ms / dt), 0.0, 1.0
    us, xs, q = np.empty(n), np.empty(n), []
    hits = {int(round(s / dt)) for s in spikes_ms}
    d_f, d_d = np.exp(-dt / tau_f), np.exp(-dt / tau_d)
    for k in range(n):
        z = 1.0 if k in hits else 0.0
        u_plus = u + U * (1 - u) * z
        if z:
            q.append(u_plus * x)
        x = 1 - d_d * (1 - x + u_plus * x * z)
        u = d_f * u_plus
        us[k], xs[k] = u, x
    return np.arange(n) * dt / 1000, us, xs, np.array(q)


@S.schematic
def synapses():
    """(a, right) The facilitating and the depressing synapse: eight spikes at 50 Hz and a probe."""
    spikes = np.append(50 + 20 * np.arange(8), 700)
    kinds = (("facilitating", S.FAC, SYN.TYPES["facilitation"], "U 0.05 · τ$_F$ 1 s"),
             ("depressing", S.DEP, SYN.TYPES["depression"], "U 0.5 · τ$_D$ 1 s"))
    fig, axs = plt.subplots(2, 2, figsize=(140 * S.MM, 96 * S.MM), sharex=True, layout="constrained")
    for c, (name, col, par, text) in enumerate(kinds):
        t, u, x, q = _tm_trace(*par, spikes)
        ax, bx = axs[0, c], axs[1, c]
        ax.plot(t, u, color=col, lw=3.4, solid_capstyle="round")
        ax.plot(t, x, color=S.INK2, lw=2.4, ls=(0, (3, 1.6)))
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.5, 1])
        ax.text(0.86, u[860] + 0.06, "u", color=col, fontsize=S.LABEL_PT, style="italic", ha="center", va="bottom")
        above = name == "depressing"
        ax.text(0.86, x[860] + (0.06 if above else -0.07), "x", color=S.INK2, fontsize=S.LABEL_PT, style="italic",
                ha="center", va="bottom" if above else "top")
        ax.set_title(name, color=col, fontsize=S.LABEL_PT, pad=S.TICK_PT + 6)
        ax.text(0, 1.04, text, transform=ax.transAxes, fontsize=S.TICK_PT - 2, color=S.INK2, va="bottom")
        rel = q / q[0]
        top = max(rel.max(), 1.0)
        bx.bar(spikes / 1000, rel, width=0.013, color=col)
        bx.axhline(1, color=S.AXIS, lw=1.4, ls=":", zorder=0)
        bx.set_ylim(0, top * 1.28)
        bx.text(0.66, top * 1.27, "probe\n0.5 s later", ha="right", va="top", fontsize=S.TICK_PT - 2, color=S.INK2,
                linespacing=1.1)
        bx.set_xlim(0, 0.9)
        bx.set_xticks([0, 0.4, 0.8])
        if c == 0:
            ax.set_ylabel("state")
            bx.set_ylabel("release\n(× first)")
    fig.supxlabel("time (s)", fontsize=S.LABEL_PT)
    S.save(fig, "fig1a_synapses")


if __name__ == "__main__":
    synapses()
