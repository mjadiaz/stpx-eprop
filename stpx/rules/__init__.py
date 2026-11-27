"""Learning rules of the paper, named as in the paper.

A name without qualifier is a local rule: "eprop" uses a fixed random feedback weight B_j and
"stpx_eprop" is the fully local STP-extended rule, with B_j in the e-prop term and its sign,
times a fixed gain, in the STP term. The suffix "_b_delta" marks symmetric
feedback: the readout weight in the e-prop term, with the exact b_j.

A rule is a gradient ("bptt", "eprop" or "stpx") plus the feedback it uses:

  learning_signal: weight of the error in the e-prop term, L_j = w_j delta.
    "readout" (W_out, symmetric e-prop), "random" (a fixed random B_j, e-prop) or
    "effective" (W_out + W^T W_out, the control e-prop + b_j delta).
  feedback: b_j of the STP term (stpx only).
    "exact" (from the weights, Eq. 14), "own_sign" (the sign of the neuron's learning-signal
    weight: sgn B_j with random feedback, Eq. 8) or "random_hop" (sum_k W_kj B_k, the exact
    form with the random B in place of the readout weights).
  gain: None scales a sign with rho = rms_j b_j from the weights; a number gamma uses the
    fixed gain gamma * rho_0 (Section III-E).
  cut: "tm_state" removes path (b2) from BPTT (Section IV-A).
  immediate_release: adds path (b1) to the STP term, under the same approximations
    (Section IV-C).
  eligibility: what the e-prop trace of a recurrent synapse filters. "release" (q_ji, Eq. 6)
    or "spike" (the presynaptic spike z_i, the trace of a static synapse: the control of
    Section IV-A; the network keeps its STP).
"""
from typing import NamedTuple, Optional


class Rule(NamedTuple):
    gradient: str = "eprop"
    learning_signal: str = "readout"
    feedback: str = "exact"
    gain: Optional[float] = None
    cut: Optional[str] = None
    immediate_release: bool = False
    eligibility: str = "release"


PRESETS = {
    "bptt": Rule("bptt"),
    "bptt_no_b2": Rule("bptt", cut="tm_state"),
    "symmetric_eprop": Rule("eprop"),                                          # Eq. 7
    "eprop": Rule("eprop", "random"),
    "eprop_spike_trace": Rule("eprop", "random", eligibility="spike"),
    "eprop_b_delta": Rule("eprop", "effective"),
    "stpx_eprop_b_delta": Rule("stpx", "readout", "exact"),                    # Eq. 15
    "stpx_random_exact": Rule("stpx", "random", "exact"),
    "stpx_random_hop": Rule("stpx", "random", "random_hop"),
    "stpx_eprop": Rule("stpx", "random", "own_sign", 16.0),                    # Eq. 8, fully local
    "stpx_eprop_b_delta_b1": Rule("stpx", "readout", "exact", immediate_release=True),
}


def resolve(spec):
    """Returns a Rule from a preset name, a Rule, or a dict of Rule fields."""
    if isinstance(spec, Rule):
        return spec
    if isinstance(spec, str):
        return PRESETS[spec]
    spec = dict(spec)
    base = PRESETS[spec.pop("preset")] if "preset" in spec else Rule()
    return base._replace(**spec)
