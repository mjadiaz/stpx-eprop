# STP-extended e-prop

Code for the paper *Local credit assignment through short-term synaptic states in spiking
networks*.

Recurrent spiking networks with Tsodyks-Markram synapses can hold a cue in synaptic states.
Writing that memory requires credit for the state that a spike leaves in the outgoing
synapses of its neuron, a path that e-prop omits. STPx e-prop adds a forward-running trace
for that state and uses only local feedback: one random weight per neuron, its sign in the
term for the synaptic state, and a fixed gain.

<p align="center">
  <img src="docs/fig1b_credit_paths.png" width="620" alt="Credit paths of a weight">
</p>

Credit paths of a weight W<sub>ji</sub> (Fig. 1b). E-prop follows the membrane of neuron j
(blue), which fades within about 20 ms. A spike of j also changes the state (u, x) of its
outgoing synapses, which lasts about a second and reaches the target neurons k at recall
(orange, path (b2)). STPx e-prop carries this state forward as a second eligibility trace.

<p align="center">
  <img src="docs/fig2c_learning.png" width="620" alt="Learning curves on delayed association">
</p>

Delayed association, 100 neurons, 10 seeds (Fig. 2c). Top: training accuracy from the random
and the matched initialization of the input weights. From the matched initialization, e-prop
remains at chance and STPx e-prop learns as BPTT does. Bottom: the exact feedback weights
b<sub>j</sub> during training, and the fixed gain that STPx e-prop uses in their place.

## Install

```bash
pip install -e .
```

Python 3.10 or later; JAX on CPU is enough for all experiments. Run the tests with
`pip install -e ".[dev]"` and `pytest tests`.

## Layout

```
stpx/              the package
  synapses.py        Tsodyks-Markram dynamics (Eq. 2) and their sensitivities (Eq. 11)
  network.py         LIF network with one STP type per neuron, forward simulation
  tasks.py           delayed association, delayed XOR, evidence accumulation
  rules/
    local.py         e-prop and STPx e-prop: forward traces and gradient estimate (Eqs. 4-16)
    feedback.py      learning signal, random feedback, b_j of the STP term (exact or the sign of B_j)
    bptt.py          surrogate-gradient BPTT, with the path through the synaptic state removable
    __init__.py      the rules of the paper as named presets
  train.py           training loop (Adam, fresh trials every update)
  experiment.py      run a config, store and load runs, test accuracy
configs/           one YAML file per experiment of the paper
scripts/           train.py, evaluate.py, paper_numbers.py
plots/             one script per figure, reading from data/; drawings in plots/static
examples/          a notebook comparing the rules on a 50-neuron network
tests/             checks of the model and the rules
data/              runs and results (not in git)
figures/           output of the plot scripts (not in git)
docs/              the two figure panels shown in this README
```

## Use

```python
import stpx
from stpx import experiment

config = {"task": {"name": "delayed_association"},
          "network": {"n": 20, "start": "matched", "stp": {"type": "facilitation"}},
          "rule": "stpx_eprop"}
results = experiment.run(config, seeds=[0, 1, 2])
```

Rules are named as in the paper (`stpx.PRESETS`). A name without qualifier is a local rule;
the suffix `_b_delta` marks the readout weight in the e-prop term together with the exact b_j.

| Preset | Rule of the paper | Feedback |
|---|---|---|
| `stpx_eprop` | STPx e-prop | random weight B_j, sgn B_j times a fixed gain |
| `eprop` | e-prop | random weight |
| `eprop_spike_trace` | e-prop with the presynaptic spike in its eligibility trace (control) | random weight |
| `stpx_eprop_b_delta` | STPx e-prop + b_j δ | readout weight, exact b_j |
| `symmetric_eprop` | symmetric e-prop | readout weight |
| `eprop_b_delta` | e-prop + b_j δ | readout weight plus b_j, no STP trace |
| `bptt`, `bptt_no_b2` | BPTT, BPTT without path (b2) | backward pass |

The intermediate variants of Table I and the rule with path (b1) added are presets as well.
A rule can also be given as a dict, e.g. `{"preset": "stpx_eprop", "gain": 4.0}`.
The network option `start` is the initialization of the input weights, `random` or `matched`.
See `examples/delayed_association_50_neurons.ipynb`.

## Reproducing the paper

The trained runs and test accuracies of the paper are on Zenodo,
[doi:10.5281/zenodo.24604653](https://doi.org/10.5281/zenodo.24604653). Unzip
`stpx-eprop-data.zip` in the repository root to obtain `data/`; the plot scripts and
`scripts/paper_numbers.py` then run without retraining. To train from scratch instead:

```bash
python scripts/train.py configs/delayed_association.yaml    # trains every run, 10 seeds each
python scripts/evaluate.py configs/*.yaml                    # held-out test accuracy -> data/results
python scripts/paper_numbers.py                              # tables and quoted numbers
python plots/fig1_model.py
python plots/fig2_delayed_association.py
python plots/fig3_network_size.py
python plots/fig4_delayed_xor.py
```

| Config | Paper |
|---|---|
| `delayed_association` | Fig. 2, Table I, Sections IV-A and IV-B |
| `network_size` | Fig. 3: 20 to 200 neurons, with BPTT without path (b2) |
| `delayed_xor`, `delayed_xor_adaptive` | Fig. 4, Table II |
| `delayed_xor_extra` | Section IV-C: random feedback with the exact b_j, path (b1) added |
| `evidence_accumulation` | Section IV-D |
| `eprop_spike_trace` | Sections IV-A and IV-D, Table I: e-prop with the spike in its eligibility trace |
| `gain_sweep` | Section IV-B: fixed gain of STPx e-prop, γ = 1, 4 and 64 |
| `delayed_association_adaptive`, `evidence_accumulation_adaptive` | Discussion, adaptive neurons |

A config has a `base` and a `grid`; the runs are the product of the grid axes
(`python scripts/train.py CONFIG --list`). Each run and seed is stored as
`data/runs/<experiment>/<run>/seed_<k>.npz`: training loss, accuracy and firing rate per
update, initial and final weights, weight snapshots, and the run's config.

## Notes

- Training is deterministic in the seed: seed `s` fixes the weights, the choice of the
  neurons with STP and the trials of every update.
- The `eval` block of a config sets the number of test trials and their PRNG key
  (`key[0] + key[1] * seed`).
- In a network where only a fraction of the neurons has STP, the other synapses are
  Tsodyks-Markram synapses without memory: they transmit `z * z` (Eq. 2 with zero time
  constants). This matters only for the surrogate gradient of BPTT.

## License

BSD 3-Clause, see `LICENSE`.
