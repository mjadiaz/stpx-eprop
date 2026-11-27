"""Backpropagation through time with surrogate gradients, the reference of all comparisons."""
import jax
import jax.numpy as jnp

from ..constants import KAPPA
from ..network import F32, initial_state, membrane, release, spike


def trial_loss(net, fx, x, y_star, m, cut=None):
    """Loss of one trial as a differentiable function of the weights.

    Args:
      cut: "tm_state" stops the gradient through the synaptic state carried between steps,
        which removes path (b2) and leaves every other path (Section IV-A).

    Returns:
      (loss, (y (T,), z (T, n))).
    """
    n = net.W.shape[0]

    def step(carry, inp):
        v, a, z, f, u, xs = carry
        x_t, y_t, m_t = inp
        u, xs, q = release(fx, u, xs, z)
        if cut == "tm_state":
            u, xs = jax.lax.stop_gradient(u), jax.lax.stop_gradient(xs)
        v, a, d = membrane(net, fx, v, a, z, q, x_t)
        z = spike(d)
        f = KAPPA * f + (1 - KAPPA) * z
        y = net.Wout @ f
        return (v, a, z, f, u, xs), (0.5 * m_t * (y - y_t) ** 2, y, z)

    z0 = jnp.zeros(n, F32)
    carry = (z0, z0, z0, z0, *initial_state(fx, n))
    _, (loss, y, z) = jax.lax.scan(jax.checkpoint(step), carry, (x, y_star, m))
    return loss.sum() / jnp.maximum(m.sum(), 1.0), (y, z)


def gradient(net, fx, X, Y, M, cut=None):
    """Batch mean: (loss, gradient Net, y (B, T), z (B, T, n))."""
    def batch_loss(net):
        loss, (y, z) = jax.vmap(lambda x, y, m: trial_loss(net, fx, x, y, m, cut))(X, Y, M)
        return loss.mean(), (y, jax.lax.stop_gradient(z))

    (loss, (y, z)), grad = jax.value_and_grad(batch_loss, has_aux=True)(net)
    return loss, grad, y, z
