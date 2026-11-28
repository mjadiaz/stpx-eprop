"""Prints the tables and the numbers quoted in the paper from the stored results.

    python scripts/evaluate.py configs/*.yaml     # once, writes data/results
    python scripts/paper_numbers.py

Accuracies are held-out test accuracies, mean over seeds, unless stated otherwise. Paired
comparisons are two-sided Wilcoxon signed-rank tests across seeds.
"""
import json

import numpy as np
from scipy.stats import wilcoxon

from stpx import experiment
from stpx.rules import feedback

RESULTS = experiment.DATA / "results"
STARTS = ("random", "matched")
SIZES = ("n20", "n50", "n100", "n200")


def acc(name, run, key="test_accuracy"):
    return np.array(json.loads((RESULTS / f"{name}.json").read_text())[run][key])


def paired(a, b):
    """Mean difference, seeds with a > b, and the p-value."""
    p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
    return f"{np.mean(a - b):+.3f} ({int(np.sum(a > b))}/{len(a)}, p {p:.3f})"


def table(title, rows, columns, cell):
    print(f"\n{title}")
    width, col = max(len(r) for r in rows) + 2, max(len(c) for c in columns) + 2
    print(" " * width + "".join(f"{c:>{col}s}" for c in columns))
    for r in rows:
        print(f"{r:{width}s}" + "".join(f"{cell(r, c):>{col}s}" for c in columns))


def mean(name, run, key="test_accuracy"):
    return f"{acc(name, run, key).mean():.3f}"


def exact_feedback(stored):
    """b_j = sum_k W_kj W_k^out at every snapshot and at the end, (seeds, records + 1, n)."""
    W = np.concatenate([stored["snapshot_W"], stored["final_W"][:, None]], 1)
    Wout = np.concatenate([stored["snapshot_Wout"], stored["final_Wout"][:, None]], 1)
    return np.einsum("srkj,srk->srj", W * (1 - np.eye(W.shape[-1])), Wout)


def writing_a_memory():
    da = "delayed_association"
    print("\n=== IV-A  STPx e-prop writes a synaptic memory (delayed association)")
    print("100 neurons:")
    for s in STARTS:
        local = acc(da, f"{s}_stpx_eprop")
        print(f"  {s:8s} STPx e-prop {local.mean():.3f}, e-prop {mean(da, f'{s}_eprop')}, BPTT {mean(da, f'{s}_bptt')}; "
              f"against BPTT {paired(local, acc(da, f'{s}_bptt'))}, "
              f"against STPx e-prop + b_j delta {paired(local, acc(da, f'{s}_stpx_eprop_b_delta'))}")
    rows = {"symmetric e-prop": "symmetric_eprop", "e-prop": "eprop", "STPx e-prop + b_j delta": "stpx_eprop_b_delta",
            "STPx e-prop": "stpx_eprop", "BPTT without (b2)": "bptt_no_b2", "BPTT": "bptt"}
    for s in STARTS:
        table(f"Fig. 3, network size, {s} initialization", list(rows), list(SIZES),
              lambda r, c: mean("network_size", f"{c}_{s}_{rows[r]}"))
    print("\nAgainst BPTT at each size, matched initialization:")
    for rule in ("stpx_eprop", "stpx_eprop_b_delta", "bptt_no_b2"):
        print(f"  {rule:20s} " + "   ".join(
            f"{n} {paired(acc('network_size', f'{n}_matched_{rule}'), acc('network_size', f'{n}_matched_bptt'))}"
            for n in SIZES))
    print("\nE-prop with the presynaptic spike in its eligibility trace against e-prop (release in the trace):")
    for s in STARTS:
        print(f"  {s:8s} " + "   ".join(
            f"{n} {mean('eprop_spike_trace', f'{n}_{s}')} | {mean('network_size', f'{n}_{s}_eprop')} "
            f"{paired(acc('eprop_spike_trace', f'{n}_{s}'), acc('network_size', f'{n}_{s}_eprop'))}" for n in SIZES[1:]))
    curve = experiment.load(da, "random_symmetric_eprop")["acc"].mean(0)
    print(f"\nSymmetric e-prop, random initialization, training accuracy: {curve[400:500].mean():.2f} around update "
          f"500, {curve[-100:].mean():.2f} at the end")


def what_the_rule_requires():
    da = "delayed_association"
    print("\n=== IV-B  What the rule requires: trace, sign and gain")
    print("Trace versus feedback (e-prop + b_j delta):")
    for s in STARTS:
        e, f, x = (acc(da, f"{s}_{r}") for r in ("symmetric_eprop", "eprop_b_delta", "stpx_eprop_b_delta"))
        print(f"  {s:8s} symmetric e-prop {e.mean():.3f}  e-prop + b_j delta {f.mean():.3f}  STPx e-prop + b_j delta "
              f"{x.mean():.3f}  feedback {np.mean(f - e):+.3f} of {np.mean(x - e):+.3f}, {paired(f, e)}")
    rows = {"STPx e-prop + b_j delta": "stpx_eprop_b_delta", "e-prop, B delta": "eprop",
            "e-prop, B delta, spike in the trace": "eprop_spike_trace",
            "B delta + exact b_j": "stpx_random_exact", "B delta + sum_k W_kj B_k": "stpx_random_hop",
            "B delta + sgn B x 16 rho0 (STPx e-prop)": "stpx_eprop", "BPTT": "bptt"}
    table("Table I", list(rows), STARTS, lambda r, c: mean("eprop_spike_trace", f"n100_{c}")
          if rows[r] == "eprop_spike_trace" else mean(da, f"{c}_{rows[r]}"))
    print("\nSTPx e-prop against the rows it replaces:")
    for s in STARTS:
        local = acc(da, f"{s}_stpx_eprop")
        print(f"  {s:8s} " + ", ".join(f"{label} {paired(local, acc(da, f'{s}_{run}'))}" for label, run in (
            ("B delta + exact b_j", "stpx_random_exact"), ("B delta + sum_k W_kj B_k", "stpx_random_hop"))))
    print("\nrho = rms_j b_j at the end of training over its initial value rho0, mean and range over seeds:")
    for rule in ("stpx_eprop_b_delta", "symmetric_eprop"):
        for s in STARTS:
            b = exact_feedback(experiment.load(da, f"{s}_{rule}"))
            ratio = np.sqrt((b[:, -1] ** 2).mean(1)) / np.sqrt((b[:, 0] ** 2).mean(1))
            print(f"  {rule:20s} {s:8s} {ratio.mean():.1f} ({ratio.min():.1f}-{ratio.max():.1f})")
    print("\nsgn B_j against sgn b_j (|b_j|-weighted) during training with STPx e-prop:")
    for s in STARTS:
        stored = experiment.load(da, f"{s}_stpx_eprop")
        b = exact_feedback(stored)
        B = np.stack([np.asarray(feedback.random_weights(experiment.run_key(seed), b.shape[-1]))
                      for seed in stored["seeds"]])[:, None]
        agree = ((np.sign(b) == np.sign(B)) * np.abs(b)).sum(2) / np.abs(b).sum(2)
        a = agree.mean(0)
        print(f"  {s:8s} start {a[0]:.2f}, update 300 {a[3]:.2f}, from update 300 on {a[3:].min():.2f}-{a[3:].max():.2f}")
    print("\nFixed gain gamma rho0 of STPx e-prop, against gamma = 16:")
    for s in STARTS:
        ref = acc(da, f"{s}_stpx_eprop")
        print(f"  {s:8s} " + "   ".join(f"gamma {g} {mean('gain_sweep', f'{s}_gain{g}')} "
                                      f"{paired(acc('gain_sweep', f'{s}_gain{g}'), ref)}" for g in (1, 4, 64))
              + f"   gamma 16 {ref.mean():.3f}")


def delayed_xor():
    nets = {"fac": "facilitation", "fac half": "facilitation_half", "dep": "depression", "dep half": "depression_half"}
    rows = {"symmetric e-prop": "symmetric_eprop", "e-prop": "eprop", "STPx e-prop + b_j delta": "stpx_eprop_b_delta",
            "STPx e-prop": "stpx_eprop", "BPTT": "bptt"}
    print("\n=== IV-C  Delayed XOR")
    table("Table II (100 neurons)", list(rows), list(nets) + ["adaptive"],
          lambda r, c: (mean("delayed_xor_adaptive", rows[r]) if not rows[r].startswith("stpx") else "--")
          if c == "adaptive" else mean("delayed_xor", f"{nets[c]}_{rows[r]}"))
    x = lambda net, rule: acc("delayed_xor", f"{net}_{rule}")
    local, exact = x("facilitation", "stpx_eprop"), x("facilitation", "stpx_eprop_b_delta")
    print("\nFacilitation in every neuron:")
    print(f"  STPx e-prop against symmetric e-prop {paired(local, x('facilitation', 'symmetric_eprop'))}, "
          f"e-prop {paired(local, x('facilitation', 'eprop'))}, BPTT {paired(local, x('facilitation', 'bptt'))}, "
          f"STPx e-prop + b_j delta {paired(local, exact)}")
    for label, run, ref in (("B delta + exact b_j", "stpx_random_exact", exact),
                            ("STPx e-prop + b_j delta, path (b1) added", "stpx_eprop_b_delta_b1", exact)):
        extra = acc("delayed_xor_extra", run)
        print(f"  {label}: {extra.mean():.3f}, against the rule without it {paired(extra, ref)}")
    adaptive = acc("delayed_xor_adaptive", "symmetric_eprop")
    print(f"  symmetric e-prop with adaptive neurons against STPx e-prop: all {paired(adaptive, local)}, "
          f"half {paired(adaptive, x('facilitation_half', 'stpx_eprop'))}")
    print("STPx e-prop + b_j delta against STPx e-prop: " + "; ".join(
        f"{label} {paired(x(n, 'stpx_eprop_b_delta'), x(n, 'stpx_eprop'))}" for label, n in list(nets.items())[1:]))
    print("Depression in every neuron, against BPTT: " + ", ".join(
        f"{r} {paired(x('depression', r), x('depression', 'bptt'))}" for r in ("stpx_eprop", "stpx_eprop_b_delta")))


def updates_to(curve, level=0.8):
    """Updates until the training accuracy of a block of 100 updates first reaches level, per seed."""
    blocks = curve.reshape(len(curve), -1, 100).mean(2)
    hit = blocks >= level
    return np.where(hit.any(1), 100 * (hit.argmax(1) + 1), 100 * (blocks.shape[1] + 1))


def learning_speed():
    print("\n=== IV-C  Updates to a training accuracy of 0.80 (median over seeds), STPx e-prop against BPTT")
    for label, name, net in (("delayed association, matched", "delayed_association", "matched"),
                             ("delayed XOR, facilitation", "delayed_xor", "facilitation"),
                             ("delayed XOR, facilitation in half", "delayed_xor", "facilitation_half")):
        local, bptt = (updates_to(experiment.load(name, f"{net}_{r}")["acc"]) for r in ("stpx_eprop", "bptt"))
        p = wilcoxon(local, bptt).pvalue if np.any(local != bptt) else 1.0
        print(f"  {label:36s} STPx e-prop {np.median(local):5.0f}, BPTT {np.median(bptt):5.0f}; "
              f"earlier in {int(np.sum(local < bptt))}/{len(local)}, later in {int(np.sum(local > bptt))}, p {p:.3f}")


def evidence():
    ev = "evidence_accumulation"
    rows = {"e-prop": "eprop", "STPx e-prop": "stpx_eprop", "BPTT": "bptt"}
    print("\n=== IV-D  Evidence accumulation")
    table("Evidence accumulation", list(rows), ["n50", "n100", "n200"], lambda r, c: mean(ev, f"{c}_{rows[r]}"))
    for n in ("n50", "n100", "n200"):
        local = acc(ev, f"{n}_stpx_eprop")
        print(f"  {n}: STPx e-prop against e-prop {paired(local, acc(ev, f'{n}_eprop'))}, "
              f"BPTT {paired(local, acc(ev, f'{n}_bptt'))}")
    spike = acc("eprop_spike_trace", "evidence_n100")
    print(f"  n100: e-prop with the spike in its trace {spike.mean():.3f}, against e-prop {paired(spike, acc(ev, 'n100_eprop'))}")


def adaptive_controls():
    name = "delayed_association_adaptive"
    rows = {"e-prop": "eprop", "symmetric e-prop": "symmetric_eprop"}
    print("\n=== Discussion  Adaptive neurons with static synapses")
    for s in STARTS:
        table(f"Delayed association, {s} initialization", list(rows), list(SIZES),
              lambda r, c: mean(name, f"{c}_{s}_{rows[r]}"))
    print("\nAdaptation removed after training, 100 neurons, symmetric e-prop: " + ", ".join(
        f"{s} {mean(name, f'n100_{s}_symmetric_eprop', 'test_accuracy_no_adaptation')}" for s in STARTS))
    print(f"Evidence accumulation, 50 neurons, symmetric e-prop: {mean('evidence_accumulation_adaptive', 'symmetric_eprop')}")


if __name__ == "__main__":
    for section in (writing_a_memory, what_the_rule_requires, delayed_xor, learning_speed, evidence, adaptive_controls):
        section()
