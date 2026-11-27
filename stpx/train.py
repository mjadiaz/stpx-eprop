"""Training loop: fresh trials every update, Adam on the gradient estimate of the rule."""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import tasks
from .network import F32, Net
from .rules import bptt, feedback, local

tmap = jax.tree_util.tree_map


class Adam(NamedTuple):
    m: Net
    s: Net
    k: jax.Array


def adam_init(net):
    zero = tmap(jnp.zeros_like, net)
    return Adam(zero, zero, jnp.zeros((), F32))


def adam_step(opt, grad, lr, b1=0.9, b2=0.999, eps=1e-8):
    """Returns the weight change and the new optimizer state."""
    k = opt.k + 1
    m = tmap(lambda m, g: b1 * m + (1 - b1) * g, opt.m, grad)
    s = tmap(lambda s, g: b2 * s + (1 - b2) * g * g, opt.s, grad)
    step = tmap(lambda m, s: -lr * (m / (1 - b1 ** k)) / (jnp.sqrt(s / (1 - b2 ** k)) + eps), m, s)
    return step, Adam(m, s, k)


def estimate_gradient(rule, net, fx, batch, B, rho0):
    """Gradient estimate of a rule on one batch: (loss, gradient Net, y, z)."""
    X, Y, M, _ = batch
    if rule.gradient == "bptt":
        return bptt.gradient(net, fx, X, Y, M, rule.cut)
    signal = feedback.learning_signal(rule, net, fx, B)
    if rule.gradient == "eprop":
        return local.gradient(net, fx, X, Y, M, signal, spike_trace=rule.eligibility == "spike")
    b = feedback.stp_feedback(rule, net, fx, signal, rho0)
    return local.gradient(net, fx, X, Y, M, signal, b, immediate=rule.immediate_release)


@partial(jax.jit, static_argnames=("task", "rule", "updates", "batch", "record_every"))
def train(net, fx, key, task, rule, updates=3000, batch=32, lr=3e-3, record_every=100):
    """Trains one network.

    Args:
      key: PRNG key of the run; update k uses the k-th key split from it.
      record_every: the weights are stored before every record_every-th update.

    Returns:
      (final Net, logs dict of (updates,) arrays, weight snapshots Net of (records, ...)).
    """
    blocks = updates // record_every
    keys = jax.random.split(key, blocks * record_every).reshape(blocks, record_every, -1)
    B = feedback.random_weights(key, net.W.shape[0])
    rho0 = jnp.sqrt(jnp.mean(feedback.exact_feedback(net, fx) ** 2)) if rule.gradient == "stpx" else None

    def update(carry, k):
        net, opt = carry
        trials = tasks.sample(task, k, batch)
        loss, grad, y, z = estimate_gradient(rule, net, fx, trials, B, rho0)
        step, opt = adam_step(opt, grad, lr)
        net = tmap(jnp.add, net, step)
        net = net._replace(W=net.W * fx.mask)
        logs = dict(loss=loss, acc=tasks.accuracy(y, trials[2], trials[3]), rate=z.mean())
        return (net, opt), logs

    def block(carry, ks):
        snapshot = carry[0]
        carry, logs = jax.lax.scan(update, carry, ks)
        return carry, (logs, snapshot)

    (net, _), (logs, snapshots) = jax.lax.scan(block, (net, adam_init(net)), keys)
    return net, tmap(lambda a: a.reshape(-1), logs), snapshots
