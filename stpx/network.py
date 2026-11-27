"""Recurrent LIF network with Tsodyks-Markram recurrent synapses (Section II-A)."""
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import synapses
from .constants import ALPHA, DT, GAMMA, KAPPA, REC_RATE_HZ, THETA, WIDTH

F32 = jnp.float32


class Net(NamedTuple):
    """Trainable weights; gradients and optimizer moments share this layout."""
    W: jax.Array      # (n, n), W[j, i] is the synapse i -> j
    Win: jax.Array    # (n, n_in)
    Wout: jax.Array   # (n,)


class STP(NamedTuple):
    """Short-term plasticity of the recurrent synapses.

    All outgoing synapses of sender j share one state (u, x), so parameters and states are
    stored per sender. Senders without STP have static synapses.
    """
    U: jax.Array        # (n,)
    d_f: jax.Array      # (n,) exp(-dt / tau_F)
    d_d: jax.Array      # (n,) exp(-dt / tau_D)
    u0: jax.Array       # (n,) initial state
    x0: jax.Array
    gain: jax.Array     # (n, n) A0 of each dynamic synapse, 0 for static synapses
    static: jax.Array   # (n, n) 1 for static synapses of a network that has STP


class Fixed(NamedTuple):
    """Everything that is not trained."""
    mask: jax.Array     # (n, n) existing recurrent synapses (no self-connections)
    beta: jax.Array     # (n,) adaptation strength, 0 for LIF neurons
    rho: jax.Array      # adaptation decay per step
    stp: Optional[STP] = None


def psi(d):
    """Surrogate derivative of the spike with respect to the membrane potential."""
    return GAMMA / WIDTH * jnp.maximum(0.0, 1.0 - jnp.abs(d) / WIDTH)


def spike(d):
    """Heaviside step in the forward pass, psi as its derivative."""
    linear = jax.lax.stop_gradient(psi(d)) * d
    return (d > 0).astype(F32) + linear - jax.lax.stop_gradient(linear)


def initial_state(fx, n):
    if fx.stp is None:
        return jnp.zeros(n, F32), jnp.ones(n, F32)
    return fx.stp.u0, fx.stp.x0


def release(fx, u, x, z):
    """Synaptic release for the spikes z of the previous step (Eq. 2).

    Returns:
      The next state (u, x), each (n,), and q (n, n): q[k, j] is the release of synapse
      j -> k. A static synapse of a network with STP is a Tsodyks-Markram synapse without
      memory, so it transmits z * z; a network without STP transmits z.
    """
    if fx.stp is None:
        return u, x, jnp.broadcast_to(z[None, :], fx.mask.shape)
    p = fx.stp
    u, x, r = synapses.step(u, x, z, p.U, p.d_f, p.d_d)
    return u, x, p.gain * r[None, :] + p.static * (z * z)[None, :]


def membrane(net, fx, v, a, z, q, x_t):
    """One step of Eq. (1), with the adaptive threshold of the control networks."""
    current = (net.W * fx.mask * q).sum(1) + (net.Win * x_t[None, :]).sum(1)
    v = ALPHA * v + (1 - ALPHA) * current - THETA * z
    a = fx.rho * a + z
    return v, a, v - THETA - fx.beta * a


def simulate(net, fx, x):
    """Runs one trial without learning.

    Returns:
      y (T,) the output and z (T, n) the spikes.
    """
    n = net.W.shape[0]

    def step(carry, x_t):
        v, a, z, f, u, xs = carry
        u, xs, q = release(fx, u, xs, z)
        v, a, d = membrane(net, fx, v, a, z, q, x_t)
        z = (d > 0).astype(F32)
        f = KAPPA * f + (1 - KAPPA) * z
        return (v, a, z, f, u, xs), (net.Wout @ f, z)

    z0 = jnp.zeros(n, F32)
    _, out = jax.lax.scan(step, (z0, z0, z0, z0, *initial_state(fx, n)), x)
    return out


def _stp(cfg, n, seed):
    """Builds the STP of a network from its config (type, fraction)."""
    U, tau_d, tau_f = synapses.resolve_type(cfg["type"])
    fraction = cfg.get("fraction", 1.0)
    sends = np.ones(n, bool)                   # senders whose outgoing synapses have STP
    if fraction < 1:
        sends[:] = False
        sends[np.random.default_rng(seed + 3000).choice(n, int(round(fraction * n)), replace=False)] = True
    mean_release, u0, x0 = synapses.stationary(U, tau_d, tau_f, REC_RATE_HZ)
    dynamic = np.broadcast_to(sends[None, :], (n, n))
    arr = lambda a, fill=0.0: jnp.asarray(np.where(sends, a, fill), F32)
    return STP(U=arr(U), d_f=arr(np.exp(-DT / tau_f)), d_d=arr(np.exp(-DT / tau_d)), u0=arr(u0), x0=arr(x0, 1.0),
               gain=jnp.asarray(np.where(dynamic, 1.0 / mean_release, 0.0), F32),
               static=jnp.asarray(~dynamic, F32))


def build(cfg, task, seed):
    """Builds one network.

    Args:
      cfg: the network config: n, start ("random" or "matched"), stp (None for static
        synapses, else type / fraction), adaptation (None, or fraction / beta / tau_ms).
      task: the task, for the number of input channels.
      seed: seed of the weights and of the choice of the STP and the adaptive neurons.

    Returns:
      (net, fx): the initial weights and the fixed part of the network.
    """
    n, n_in = cfg["n"], task.n_in
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((n, n)) * 0.9 / np.sqrt(n) * (1 - np.eye(n))
    Win = rng.standard_normal((n, n_in)) * 1.4 + 0.3
    if cfg.get("start", "random") == "matched":       # no neuron prefers a cue (Section II-B)
        Win[:, task.group:2 * task.group] = Win[:, :task.group]
    Wout = rng.standard_normal(n) / np.sqrt(n)
    adapt = cfg.get("adaptation") or {}
    beta = np.zeros(n)
    beta[rng.choice(n, int(round(adapt.get("fraction", 0.0) * n)), replace=False)] = adapt.get("beta", 0.0)
    fx = Fixed(mask=jnp.asarray(1 - np.eye(n), F32), beta=jnp.asarray(beta, F32),
               rho=jnp.asarray(np.exp(-DT / adapt.get("tau_ms", 1200.0)), F32),
               stp=_stp(cfg["stp"], n, seed) if cfg.get("stp") else None)
    return Net(W=jnp.asarray(W, F32), Win=jnp.asarray(Win, F32), Wout=jnp.asarray(Wout, F32)), fx
