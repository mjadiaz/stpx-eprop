"""The three tasks of the paper (Section II-B): input spikes, target and loss mask per trial."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .constants import DT


class DelayedAssociation(NamedTuple):
    """A cue on input group A or B, a delay, then a recall volley on both groups.

    The target is +1 after cue A and -1 after cue B, in the recall window only. With xor=True,
    two cues arrive together, each on its own half of group A or B, and the target is +1 when
    the two cues are on different groups (delayed XOR).
    """
    delay_ms: float = 800.0     # cue onset to recall window
    t0_ms: float = 200.0        # cue onset
    cue_ms: float = 50.0
    window_ms: float = 50.0
    group: int = 4              # channels per cue group
    bg_hz: float = 2.0          # background rate of the cue channels
    cue_hz: float = 80.0
    recall_hz: float = 50.0
    noise: int = 4              # noise channels
    noise_hz: float = 20.0
    xor: bool = False

    @property
    def n_in(self):
        return 2 * self.group + self.noise

    @property
    def t0(self):
        return round(self.t0_ms / DT)

    @property
    def window(self):
        """(first, last + 1) step of the recall window."""
        lo = self.t0 + round(self.delay_ms / DT)
        return lo, lo + round(self.window_ms / DT)

    @property
    def steps(self):
        return self.window[1]

    def masks(self):
        """Returns the cue mask and the recall-window mask, each (T,)."""
        t = np.arange(self.steps)
        cue = (t >= self.t0) & (t < self.t0 + round(self.cue_ms / DT))
        lo, hi = self.window
        return cue.astype(np.float32), ((t >= lo) & (t < hi)).astype(np.float32)


class EvidenceAccumulation(NamedTuple):
    """Evidence accumulation of Bellec et al. (2020): report which side received more cues.

    Channels: left, right, recall and background groups. Seven cues, each on the favoured side
    with probability p_major, then a delay and a recall volley.
    """
    n_cues: int = 7
    cue_ms: float = 100.0
    gap_ms: float = 50.0
    delay_ms: float = 1050.0
    recall_ms: float = 150.0
    group: int = 10
    cue_hz: float = 40.0
    recall_hz: float = 40.0
    bg_hz: float = 10.0
    p_major: float = 0.7

    @property
    def n_in(self):
        return 4 * self.group

    @property
    def window(self):
        lo = round((self.n_cues * (self.cue_ms + self.gap_ms) + self.delay_ms) / DT)
        return lo, lo + round(self.recall_ms / DT)

    @property
    def steps(self):
        return self.window[1]

    def cue_index(self):
        """Returns (T,): the cue shown at each step, -1 outside the cues."""
        k = np.full(self.steps, -1)
        period, on = round((self.cue_ms + self.gap_ms) / DT), round(self.cue_ms / DT)
        for c in range(self.n_cues):
            k[c * period: c * period + on] = c
        return k

    def masks(self):
        t = np.arange(self.steps)
        lo, hi = self.window
        return (self.cue_index() >= 0).astype(np.float32), ((t >= lo) & (t < hi)).astype(np.float32)


TASKS = {
    "delayed_association": lambda **kw: DelayedAssociation(**kw),
    "delayed_xor": lambda **kw: DelayedAssociation(**{"group": 8, "xor": True, **kw}),
    "evidence_accumulation": lambda **kw: EvidenceAccumulation(**kw),
}


def make_task(cfg):
    """Builds a task from its config, {"name": ..., **parameters}."""
    cfg = dict(cfg)
    return TASKS[cfg.pop("name")](**cfg)


def sample(task, key, batch):
    """Draws a balanced batch of trials.

    Returns:
      X (B, T, n_in) input spikes, Y (B, T) target, M (B, T) loss mask, label (B,) in {+1, -1}.
    """
    if isinstance(task, EvidenceAccumulation):
        return _sample_evidence(task, key, batch)
    k_label, k_spikes, _ = jax.random.split(key, 3)
    cue, window = (jnp.asarray(a) for a in task.masks())
    g = task.group
    ch = jnp.arange(task.n_in)
    in_a, in_b = ch < g, (ch >= g) & (ch < 2 * g)
    if task.xor:
        # The four cue combinations are balanced; neither cue alone predicts the label.
        c1 = jnp.where(jnp.arange(batch) % 4 < 2, 1.0, -1.0)
        c2 = c1 * jnp.where(jnp.arange(batch) % 2 == 0, 1.0, -1.0)
        perm = jax.random.permutation(k_label, batch)
        c1, c2 = c1[perm], c2[perm]
        label = -c1 * c2
        half1 = (ch % g) < g // 2
        on1 = jnp.where(c1[:, None] > 0, (in_a & half1)[None, :], (in_b & half1)[None, :])
        on2 = jnp.where(c2[:, None] > 0, (in_a & ~half1)[None, :], (in_b & ~half1)[None, :])
        cued = on1 | on2
    else:
        label = jax.random.permutation(k_label, jnp.where(jnp.arange(batch) % 2 == 0, 1.0, -1.0))
        cued = jnp.where(label[:, None] > 0, in_a[None, :], in_b[None, :])
    base = np.r_[np.full(2 * g, task.bg_hz), np.full(task.noise, task.noise_hz)]
    rate = jnp.broadcast_to(jnp.asarray(base, jnp.float32), (batch, task.steps, task.n_in))
    rate = jnp.where(cue[None, :, None] * cued[:, None, :] > 0, task.cue_hz, rate)
    rate = jnp.where(window[None, :, None] * (in_a | in_b)[None, None, :] > 0, task.recall_hz, rate)
    X = (jax.random.uniform(k_spikes, rate.shape) < rate * DT / 1000).astype(jnp.float32)
    M = jnp.broadcast_to(window[None, :], (batch, task.steps))
    return X, label[:, None] * M, M, label


def _sample_evidence(task, key, batch):
    k_major, k_side, _, k_spikes = jax.random.split(key, 4)
    n, g = task.n_cues, task.group
    p_left = jnp.where(jax.random.bernoulli(k_major, 0.5, (batch,)), task.p_major, 1.0 - task.p_major)
    side = jnp.where(jax.random.uniform(k_side, (batch, n)) < p_left[:, None], 1.0, -1.0)   # +1 left
    rate = jnp.full((batch, n), task.cue_hz, jnp.float32)
    label = jnp.sign((side * rate).sum(1) / (n * task.cue_hz))
    k = task.cue_index()
    on = jnp.asarray(k >= 0, jnp.float32)
    kc = jnp.asarray(np.maximum(k, 0))
    s_t, r_t = side[:, kc] * on, rate[:, kc] * on
    window = jnp.asarray(task.masks()[1])
    left, right = jnp.where(s_t > 0, r_t, 0.0), jnp.where(s_t < 0, r_t, 0.0)
    per_group = jnp.stack([left, right, jnp.broadcast_to(window * task.recall_hz, left.shape),
                           jnp.full(left.shape, task.bg_hz)], -1)
    rate_all = jnp.repeat(per_group, g, axis=-1)
    X = (jax.random.uniform(k_spikes, rate_all.shape) < rate_all * DT / 1000).astype(jnp.float32)
    M = jnp.broadcast_to(window[None, :], (batch, task.steps))
    return X, label[:, None] * M, M, label


def accuracy(y, M, label):
    """Fraction of trials whose mean output in the recall window has the sign of the target."""
    mean = (y * M).sum(1) / jnp.maximum(M.sum(1), 1.0)
    return jnp.mean(jnp.sign(mean) == label)
