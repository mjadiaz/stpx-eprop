"""Trains the runs of an experiment config and stores one file per run and seed.

    python scripts/train.py configs/delayed_association.yaml                # every run, 10 seeds
    python scripts/train.py configs/delayed_association.yaml --run matched_stpx_eprop --seeds 0 1
    python scripts/train.py configs/delayed_association.yaml --list         # run names
    python scripts/train.py configs/delayed_association.yaml --job 17       # one (run, seed) pair, for job arrays
    python scripts/train.py configs/delayed_association.yaml --count        # number of (run, seed) pairs

Seeds that are already stored are skipped.
"""
import argparse

from stpx import experiment
from stpx.config import load_experiment


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--run", nargs="*", help="run names (default: all)")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
    ap.add_argument("--list", action="store_true", help="print the run names and exit")
    ap.add_argument("--job", type=int, help="index of one (run, seed) pair in the list of all pairs")
    ap.add_argument("--count", action="store_true", help="print the number of (run, seed) pairs and exit")
    args = ap.parse_args()

    name, runs = load_experiment(args.config)
    if args.list or args.count:
        print(len(runs) * len(args.seeds) if args.count else "\n".join(runs))
        return
    todo = [(run, [s]) for run in runs for s in args.seeds] if args.job is not None else \
        [(run, args.seeds) for run in (args.run or runs)]
    if args.job is not None:
        todo = todo[args.job:args.job + 1]
    for run, seeds in todo:
        seeds = [s for s in seeds if not (experiment.run_dir(name, run) / f"seed_{s}.npz").exists()]
        if not seeds:
            continue
        for result in experiment.run(runs[run], seeds):
            path = experiment.save(name, run, result)
            print(f"{name}/{run} seed {int(result['seed'])}: training accuracy "
                  f"{result['acc'][-100:].mean():.3f} -> {path}", flush=True)


if __name__ == "__main__":
    main()
