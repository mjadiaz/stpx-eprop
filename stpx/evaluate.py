"""Held-out test accuracy of trained networks."""
import jax

from . import tasks
from .network import simulate


@jax.jit
def _outputs(net, fx, X):
    return jax.vmap(lambda x: simulate(net, fx, x))(X)


def test_accuracy(net, fx, task, key, trials=512):
    """Sign accuracy on fresh trials, weights fixed."""
    X, _, M, label = tasks.sample(task, key, trials)
    y, _ = _outputs(net, fx, X)
    return float(tasks.accuracy(y, M, label))


def without_adaptation(fx):
    """The network with the adaptation of its neurons removed after training."""
    return fx._replace(beta=fx.beta * 0.0)
