"""Feedback weights of the local rules: the learning signal and b_j of the STP term."""
import jax
import jax.numpy as jnp
import numpy as np


def random_weights(key, n):
    """Fixed random feedback B_j ~ N(0, 1/n) of e-prop."""
    return jax.random.normal(jax.random.fold_in(key, 5151), (n,)) / np.sqrt(n)


def effective_readout(net, fx):
    """W_out + W^T W_out: the readout weight plus the one-hop feedback b_j of the targets."""
    return net.Wout + (net.W * fx.mask).T @ net.Wout


def learning_signal(rule, net, fx, B):
    """Weight w_j of the error in the e-prop term, L_j = w_j delta (Eq. 7)."""
    return {"readout": net.Wout, "random": B, "effective": effective_readout(net, fx)}[rule.learning_signal]


def exact_feedback(net, fx, readout=None):
    """Exact feedback of the STP term, b_j = sum_k W_kj A0_kj w_k (Eq. 14), (n,).

    readout replaces W_out, e.g. with the random B.
    """
    out = net.Wout if readout is None else readout
    return (net.W * fx.mask * fx.stp.gain).T @ out


def stp_feedback(rule, net, fx, signal, rho0):
    """Feedback b_j that the STP term uses, (n,).

    The sign rule replaces the magnitude of b_j with one scale for the whole network: rho,
    the r.m.s. of the exact b_j, or the fixed gain gamma * rho_0 (Section III-E).
    """
    if rule.feedback == "exact":
        return exact_feedback(net, fx)
    if rule.feedback == "random_hop":                    # b_j = sum_k W_kj B_k
        return exact_feedback(net, fx, signal)
    if rule.feedback == "own_sign":                      # sgn B_j with random feedback (Eq. 8)
        scale = rule.gain * rho0 if rule.gain else jnp.sqrt(jnp.mean(exact_feedback(net, fx) ** 2))
        return jnp.sign(signal) * scale
    raise ValueError(f"unknown feedback {rule.feedback!r}")
