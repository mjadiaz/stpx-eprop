"""Scores the stored runs of experiment configs on held-out trials.

    python scripts/evaluate.py configs/*.yaml

Writes data/results/<experiment>.json: per run, the seeds, their test accuracy and their
training accuracy over the last 100 updates; for networks with adaptive neurons also the
test accuracy with adaptation removed after training.
"""
import json
import sys

from stpx import experiment
from stpx.config import load_experiment


def main(configs):
    out_dir = experiment.DATA / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for config in configs:
        name, runs = load_experiment(config)
        results = {}
        for run in runs:
            try:
                stored = experiment.load(name, run)
            except FileNotFoundError:
                continue
            entry = dict(seeds=stored["seeds"], test_accuracy=experiment.test_accuracy(stored).tolist(),
                         train_accuracy=stored["acc"][:, -100:].mean(1).tolist())
            if stored["config"]["network"].get("adaptation"):
                entry["test_accuracy_no_adaptation"] = experiment.test_accuracy(stored, remove_adaptation=True).tolist()
            results[run] = entry
            print(f"{name}/{run}: test accuracy {sum(entry['test_accuracy']) / len(entry['seeds']):.3f} "
                  f"({len(entry['seeds'])} seeds)", flush=True)
        (out_dir / f"{name}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
