"""STP-extended e-prop: local learning rules that write memories into short-term plasticity."""
from . import evaluate, experiment, rules, synapses, tasks
from .network import Fixed, Net, build, simulate
from .rules import PRESETS, Rule
from .tasks import make_task
from .train import train

__all__ = ["Fixed", "Net", "PRESETS", "Rule", "build", "evaluate", "experiment", "make_task", "rules",
           "simulate", "synapses", "tasks", "train"]
