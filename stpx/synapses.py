"""Tsodyks-Markram short-term plasticity (Eq. 2) and its sensitivities (Eq. 11)."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .constants import DT

# Synapse types as (U, tau_D ms, tau_F ms).
TYPES = {
    "facilitation": (0.05, 100.0, 1000.0),
    "depression": (0.5, 1000.0, 20.0),
}


def resolve_type(spec):
    """Returns (U, tau_D, tau_F) for a type name or an explicit triple."""
    return TYPES[spec] if isinstance(spec, str) else tuple(float(v) for v in spec)


def step(u, x, z, U, d_f, d_d):
    """One step of Eq. (2) for the presynaptic spike z of the previous step.

    Returns:
      The next state (u, x) and the release per spike amplitude, u+ x z (without A0).
    """
    u_plus = u + U * (1.0 - u) * z
    return d_f * u_plus, 1.0 - d_d * (1.0 - x + u_plus * x * z), u_plus * x * z


class Sensitivity(NamedTuple):
    """Coefficients of Eq. (11), per unit A0, for the state s = (u, x)."""
    uu: object   # J_s: d u' / d u
    xu: object   # J_s: d x' / d u
    xx: object   # J_s: d x' / d x   (d u' / d x = 0)
    u_z: object  # j_z: d u' / d z
    x_z: object  # j_z: d x' / d z
    q_u: object  # q_s: d q / d u
    q_x: object  # q_s: d q / d x
    q_z: object  # q_z: d q / d z, the immediate release (b1)


def sensitivity(u, x, z, U, d_f, d_d):
    """Derivatives of one step of Eq. (2) with respect to its state and its spike (Eq. 11)."""
    u_plus = u + U * (1.0 - u) * z
    dq_dz = x * (u_plus + z * U * (1.0 - u))
    return Sensitivity(
        uu=d_f * (1.0 - U * z),
        xu=-d_d * x * z * (1.0 - U * z),
        xx=d_d * (1.0 - u_plus * z),
        u_z=d_f * U * (1.0 - u),
        x_z=-d_d * dq_dz,
        q_u=x * z * (1.0 - U * z),
        q_x=u_plus * z,
        q_z=dq_dz,
    )


@lru_cache(maxsize=None)
def stationary(U, tau_d, tau_f, rate_hz, duration_s=200.0):
    """Statistics of a synapse driven by a Poisson train at rate_hz.

    Returns:
      (mean release per spike without A0, mean u, mean x). The first sets A0 so that a spike
      transmits 1 on average at this rate; the other two are the initial state of a trial.
    """
    rng = np.random.default_rng(0)
    spikes = rng.random(int(duration_s * 1000 / DT)) < rate_hz * DT / 1000
    d_f, d_d = np.exp(-DT / tau_f), np.exp(-DT / tau_d)
    u, x = 0.0, 1.0
    q_sum = u_sum = x_sum = 0.0
    burn = len(spikes) // 10
    for t, s in enumerate(spikes):
        u_plus = u + U * (1 - u) * s
        if t >= burn:
            q_sum += u_plus * x * s
            u_sum += u
            x_sum += x
        u, x = d_f * u_plus, 1 - d_d * (1 - x + u_plus * x * s)
    n = len(spikes) - burn
    return q_sum / max(spikes[burn:].sum(), 1), u_sum / n, x_sum / n


def simulate(U, tau_d, tau_f, spikes):
    """Release per spike (without A0) of one synapse from rest, for a spike train (T,) in steps."""
    d_f, d_d = np.exp(-DT / tau_f), np.exp(-DT / tau_d)
    u, x, out = 0.0, 1.0, []
    for z in spikes:
        u, x, r = step(u, x, float(z), U, d_f, d_d)
        out.append(r)
    return np.array(out)
