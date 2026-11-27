"""Experiment configs: one YAML file per experiment, expanded into runs.

A file has a base config and a grid. Each grid axis maps a label to overrides of the base
(dotted keys); the runs are the product of the axes, named by their labels.
"""
import copy
import itertools
import json
from pathlib import Path

import yaml


def _set(cfg, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        cfg = cfg.setdefault(k, {})
    cfg[keys[-1]] = value


def load_experiment(path):
    """Returns (experiment name, {run name: run config}) of a YAML file."""
    spec = yaml.safe_load(Path(path).read_text())
    axes = spec.get("grid", {})
    runs = {}
    for labels in itertools.product(*(axis.keys() for axis in axes.values())):
        cfg = copy.deepcopy(spec["base"])
        for axis, label in zip(axes.values(), labels):
            for key, value in (axis[label] or {}).items():
                _set(cfg, key, copy.deepcopy(value))
        runs["_".join(str(l) for l in labels) or "run"] = cfg
    return spec["name"], runs


def canonical(cfg):
    """A config as a sorted JSON string, to store with a run and to compare runs."""
    return json.dumps(cfg, sort_keys=True)
