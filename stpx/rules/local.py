"""Forward-running local rules: e-prop and its STP extension (Section III).

Both rules run with the trial and keep, per synapse i -> j, traces that are driven by the
release q_ji onto neuron j. e-prop (Eqs. 4-7) follows how W_ji changes the spikes of j
through its own membrane. STPx e-prop adds the terminal-state trace S_ji (Eq. 16): how W_ji
changes the state (u, x) of the outgoing synapses of j, and through it the later release
onto the targets of j (path (b2) of Eq. 10). The variables of a synapse are those of Eqs. (6) and (16).
"""
import jax
import jax.numpy as jnp

from .. import synapses
from ..constants import ALPHA, KAPPA
from ..network import F32, Net, initial_state, membrane, psi, release


def _chain(eps, eps_a, bar, drive, psi_prev, psi_now, decay, beta):
    """Eligibility chain of neuron j for an input-like drive.

    Membrane filter, gate psi_j and readout filter (Eqs. 6 and 16); eps_a is the adaptation
    component of adaptive neurons. The STP term passes its drive r_ji through the same filter,
    which is the gate swap of Eq. (14).

    Returns:
      The new (eps, eps_a, filtered eligibility) and the eligibility e before the filter.
    """
    eps_new = ALPHA * eps + (1 - ALPHA) * drive
    eps_a = psi_prev[:, None] * eps + decay[:, None] * eps_a
    e = psi_now[:, None] * (eps_new - beta[:, None] * eps_a)
    return eps_new, eps_a, KAPPA * bar + (1 - KAPPA) * e, e


def _step(c, inp, net, fx, inv_m, signal, feedback, immediate, spike_trace):
    x_t, y_star, m_t = inp
    stp = fx.stp
    if feedback is not None:
        s = synapses.sensitivity(c["u"], c["x"], c["z"], stp.U, stp.d_f, stp.d_d)
    u, xs, q = release(fx, c["u"], c["x"], c["z"])
    new = dict(c, u=u, x=xs)

    if feedback is not None:
        # Terminal-state trace S_ji = d(u, x)_j / dW_ji (Eq. 16), and the change it causes in
        # the release onto the targets of j, r_ji (Eq. 10, path (b2)).
        e_prev = c["e"]                                                    # (n, P)
        r = s.q_u[:, None] * c["S_u"] + s.q_x[:, None] * c["S_x"]          # (n, P)
        if immediate:                                                      # + path (b1) of Eq. (10)
            r = r + s.q_z[:, None] * e_prev
        new["S_u"] = s.uu[:, None] * c["S_u"] + s.u_z[:, None] * e_prev
        new["S_x"] = s.xu[:, None] * c["S_u"] + s.xx[:, None] * c["S_x"] + s.x_z[:, None] * e_prev
        drive = feedback[:, None] * r                                      # b_j r_ji

    v, a, d = membrane(net, fx, c["v"], c["a"], c["z"], q, x_t)
    z, psi_now = (d > 0).astype(F32), psi(d)
    f = KAPPA * c["f"] + (1 - KAPPA) * z
    decay = fx.rho - c["psi"] * fx.beta

    # e-prop: eligibility of every input of j, recurrent releases and input spikes (Eq. 6).
    # The control "spike" filters the presynaptic spike in place of the release.
    q_e = jnp.broadcast_to(c["z"][None, :], q.shape) if spike_trace else q
    inputs = jnp.concatenate([q_e, jnp.broadcast_to(x_t[None, :], net.Win.shape)], axis=1)
    eps, eps_a, e_bar, e = _chain(c["eps"], c["eps_a"], c["e_bar"], inputs, c["psi"], psi_now, decay, fx.beta)

    y = net.Wout @ f
    err = m_t * (y - y_star)
    delta = err * inv_m
    new.update(v=v, a=a, z=z, psi=psi_now, f=f, eps=eps, eps_a=eps_a, e_bar=e_bar, e=e,
               g=c["g"] + (signal * delta)[:, None] * e_bar, g_out=c["g_out"] + delta * f,
               loss=c["loss"] + 0.5 * err * err * inv_m)
    if feedback is not None:
        # STP term of Eq. (15): the error times the filtered drive, with the gate of j.
        mu, mu_a, r_bar, _ = _chain(c["mu"], c["mu_a"], c["r_bar"], drive, c["psi"], psi_now, decay, fx.beta)
        new.update(mu=mu, mu_a=mu_a, r_bar=r_bar, g=new["g"] + delta * r_bar)
    return new, (y, z)


def trial(net, fx, x, y_star, m, signal, feedback=None, immediate=False, spike_trace=False):
    """Runs one trial and accumulates the gradient estimate of a local rule.

    Args:
      signal: (n,) weight of the error in the e-prop term (Eq. 7).
      feedback: (n,) feedback b_j of the STP term (Eq. 15), or None for e-prop alone.
      immediate: adds the immediate release, path (b1), to the drive of the STP term.
      spike_trace: the e-prop trace of a recurrent synapse filters the presynaptic spike
        instead of the release.

    Returns:
      (loss, gradient Net, y (T,), z (T, n)).
    """
    n, n_in = net.Win.shape
    z0, zp = jnp.zeros(n, F32), jnp.zeros((n, n + n_in), F32)
    u, xs = initial_state(fx, n)
    c = dict(v=z0, a=z0, z=z0, psi=z0, f=z0, u=u, x=xs, eps=zp, eps_a=zp, e_bar=zp, e=zp, g=zp,
             g_out=z0, loss=jnp.zeros((), F32))
    if feedback is not None:
        zs = jnp.zeros(u.shape + (n + n_in,), F32)
        c.update(S_u=zs, S_x=zs, mu=zp, mu_a=zp, r_bar=zp)
    inv_m = 1.0 / jnp.maximum(m.sum(), 1.0)
    step = lambda c, inp: _step(c, inp, net, fx, inv_m, signal, feedback, immediate, spike_trace)
    c, (y, z) = jax.lax.scan(step, c, (x, y_star, m))
    grad = Net(W=c["g"][:, :n] * fx.mask, Win=c["g"][:, n:], Wout=c["g_out"])
    return c["loss"], grad, y, z


def gradient(net, fx, X, Y, M, signal, feedback=None, immediate=False, spike_trace=False):
    """Batch mean of trial: (loss, gradient Net, y (B, T), z (B, T, n))."""
    one = lambda x, y, m: trial(net, fx, x, y, m, signal, feedback, immediate, spike_trace)
    loss, grad, y, z = jax.vmap(one)(X, Y, M)
    return loss.mean(), jax.tree_util.tree_map(lambda a: a.mean(0), grad), y, z
