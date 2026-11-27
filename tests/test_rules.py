"""Checks of the model and the rules. Run with pytest, or directly: python tests/test_rules.py."""
import jax
import jax.numpy as jnp
import numpy as np

import stpx
from stpx import experiment, rules, synapses, tasks
from stpx.rules import bptt, feedback, local

TASK = stpx.make_task({"name": "delayed_association"})
FAC = {"n": 12, "start": "random", "stp": {"type": "facilitation"}}


def _batch(task=TASK, trials=8):
    return tasks.sample(task, jax.random.PRNGKey(1), trials)[:3]


def test_sensitivity_matches_autodiff():
    """The coefficients of Eq. (11) are the derivatives of one step of Eq. (2)."""
    U, d_f, d_d = 0.2, 0.9, 0.8
    for z in (0.0, 1.0):
        u, x = 0.3, 0.7
        f = lambda u, x, z: jnp.stack(synapses.step(u, x, z, U, d_f, d_d))      # (u', x', q)
        du, dx, dz = (np.asarray(jax.jacfwd(f, i)(u, x, z)) for i in range(3))
        s = synapses.sensitivity(u, x, z, U, d_f, d_d)
        np.testing.assert_allclose([s.uu, s.xu, s.q_u], du, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose([0.0, s.xx, s.q_x], dx, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose([s.u_z, s.x_z, s.q_z], dz, rtol=1e-5, atol=1e-7)


def test_matched_initialization_has_no_cue_preference():
    net, _ = stpx.build(dict(FAC, start="matched"), TASK, seed=0)
    g = TASK.group
    np.testing.assert_array_equal(net.Win[:, :g], net.Win[:, g:2 * g])


def test_stpx_without_feedback_is_eprop():
    net, fx = stpx.build(FAC, TASK, seed=0)
    X, Y, M = _batch()
    g_eprop = local.gradient(net, fx, X, Y, M, net.Wout)[1]
    g_stpx = local.gradient(net, fx, X, Y, M, net.Wout, jnp.zeros(FAC["n"]))[1]
    for a, b in zip(g_eprop, g_stpx):
        np.testing.assert_allclose(a, b, atol=1e-7)


def test_stp_term_changes_the_gradient():
    net, fx = stpx.build(FAC, TASK, seed=0)
    X, Y, M = _batch()
    g_eprop = local.gradient(net, fx, X, Y, M, net.Wout)[1]
    g_stpx = local.gradient(net, fx, X, Y, M, net.Wout, feedback.exact_feedback(net, fx))[1]
    assert float(jnp.abs(g_stpx.Win - g_eprop.Win).max()) > 0
    np.testing.assert_allclose(g_stpx.Wout, g_eprop.Wout, atol=1e-7)       # the readout learns as in e-prop


def test_immediate_release_adds_to_the_stp_term():
    """Path (b1) changes the estimate for the recurrent and input weights, not for the readout."""
    net, fx = stpx.build(FAC, TASK, seed=0)
    X, Y, M = _batch()
    b = feedback.exact_feedback(net, fx)
    without = local.gradient(net, fx, X, Y, M, net.Wout, b)[1]
    added = local.gradient(net, fx, X, Y, M, net.Wout, b, immediate=True)[1]
    assert float(jnp.abs(added.Win - without.Win).max()) > 0
    np.testing.assert_allclose(added.Wout, without.Wout, atol=1e-7)


def test_spike_trace_differs_from_the_release_trace_only_with_stp():
    """With static synapses the release is the spike, so the control equals e-prop."""
    X, Y, M = _batch()
    static = {"n": 12, "stp": None, "adaptation": {"fraction": 0.5, "tau_ms": 1000.0, "beta": 0.24}}
    net, fx = stpx.build(static, TASK, seed=0)
    for a, b in zip(local.gradient(net, fx, X, Y, M, net.Wout)[1],
                    local.gradient(net, fx, X, Y, M, net.Wout, spike_trace=True)[1]):
        np.testing.assert_allclose(a, b, atol=1e-7)
    net, fx = stpx.build(FAC, TASK, seed=0)
    release = local.gradient(net, fx, X, Y, M, net.Wout)[1]
    spike = local.gradient(net, fx, X, Y, M, net.Wout, spike_trace=True)[1]
    assert float(jnp.abs(release.W - spike.W).max()) > 0
    np.testing.assert_allclose(release.Win, spike.Win, atol=1e-7)          # input synapses are static


def test_cutting_the_synaptic_state_needs_stp():
    """Without STP there is no path (b2), so the cut leaves BPTT unchanged."""
    static = {"n": 12, "stp": None, "adaptation": {"fraction": 0.5, "tau_ms": 1000.0, "beta": 0.24}}
    net, fx = stpx.build(static, TASK, seed=0)
    X, Y, M = _batch()
    for a, b in zip(bptt.gradient(net, fx, X, Y, M)[1], bptt.gradient(net, fx, X, Y, M, cut="tm_state")[1]):
        np.testing.assert_allclose(a, b, atol=1e-7)
    net, fx = stpx.build(FAC, TASK, seed=0)
    full, cut = bptt.gradient(net, fx, X, Y, M)[1], bptt.gradient(net, fx, X, Y, M, cut="tm_state")[1]
    assert float(jnp.abs(full.Win - cut.Win).max()) > 0


def test_every_preset_trains_on_every_network():
    networks = [FAC, dict(FAC, stp={"type": "depression", "fraction": 0.5}),
                dict(FAC, stp={"type": [0.025, 100.0, 2000.0]})]
    for network in networks:
        for name in rules.PRESETS:
            cfg = {"task": {"name": "delayed_xor"}, "network": network, "rule": name,
                   "train": {"updates": 4, "record_every": 2}}
            result = experiment.run(cfg, [0])[0]
            assert np.isfinite(result["loss"]).all(), (network, name)
            assert result["snapshot_W"].shape == (2, 12, 12)


def test_runs_are_reproducible_and_independent_of_the_other_seeds():
    cfg = {"task": {"name": "delayed_association"}, "network": FAC, "rule": "stpx_eprop",
           "train": {"updates": 6, "record_every": 3}}
    alone = experiment.run(cfg, [1])[0]
    together = experiment.run(cfg, [0, 1])[1]
    np.testing.assert_allclose(alone["final_W"], together["final_W"], atol=1e-6)
    np.testing.assert_allclose(alone["loss"], together["loss"], atol=1e-6)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
