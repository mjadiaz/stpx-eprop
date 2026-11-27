"""Running and storing experiments: one file per run and seed under data/runs."""
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import evaluate, rules, tasks
from .network import Net, build
from .train import train

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN_DEFAULTS = dict(updates=3000, batch=32, lr=3e-3, record_every=100)


def run_key(seed):
    return jax.random.fold_in(jax.random.PRNGKey(0), seed)


def run(cfg, seeds):
    """Trains the networks of one run config, one per seed, in parallel.

    Returns:
      A list of per-seed results: training logs, initial and final weights, snapshots.
    """
    task, rule = tasks.make_task(cfg["task"]), rules.resolve(cfg["rule"])
    built = [build(cfg["network"], task, s) for s in seeds]
    stack = lambda trees: jax.tree_util.tree_map(lambda *a: jnp.stack(a), *trees)
    nets, fxs = stack([b[0] for b in built]), stack([b[1] for b in built])
    keys = jnp.stack([run_key(s) for s in seeds])
    kw = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
    lr = kw.pop("lr")
    start = time.time()
    final, logs, snaps = jax.vmap(lambda n, f, k: train(n, f, k, task, rule, lr=lr, **kw))(nets, fxs, keys)
    seconds = (time.time() - start) / len(seeds)
    results = []
    for i, seed in enumerate(seeds):
        out = {k: np.asarray(v[i]) for k, v in logs.items()}
        for name, tree in (("init", nets), ("final", final), ("snapshot", snaps)):
            out.update({f"{name}_{f}": np.asarray(a[i]) for f, a in zip(Net._fields, tree)})
        out["config"] = np.array(json.dumps(cfg, sort_keys=True))
        out["seed"], out["seconds"] = np.array(seed), np.array(seconds)
        results.append(out)
    return results


def run_dir(experiment, name):
    return DATA / "runs" / experiment / name


def save(experiment, name, result):
    path = run_dir(experiment, name) / f"seed_{int(result['seed'])}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(path)                      # a stored seed is always complete
    return path


def load(experiment, name, seeds=None):
    """Loads the stored seeds of a run.

    Returns:
      A dict of arrays stacked over seeds (first axis), with "config" as a dict and "seeds".
    """
    files = sorted(run_dir(experiment, name).glob("seed_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    if seeds is not None:
        files = [f for f in files if int(f.stem.split("_")[1]) in seeds]
    if not files:
        raise FileNotFoundError(f"no stored seeds for {experiment}/{name}")
    return stack([dict(np.load(f)) for f in files])


def stack(results):
    """Stacks per-seed results (from run or from files) over seeds, as load returns them."""
    out = {k: np.stack([r[k] for r in results]) for k in results[0] if k not in ("config", "seed")}
    out["config"] = json.loads(str(results[0]["config"]))
    out["seeds"] = [int(r["seed"]) for r in results]
    return out


def network(result, i):
    """Rebuilds the network of the i-th stored seed with its final weights: (task, net, fx)."""
    cfg = result["config"]
    task = tasks.make_task(cfg["task"])
    _, fx = build(cfg["network"], task, result["seeds"][i])
    net = Net(*(jnp.asarray(result[f"final_{f}"][i]) for f in Net._fields))
    return task, net, fx


def test_accuracy(result, remove_adaptation=False):
    """Held-out test accuracy of every stored seed of a run, as its config's eval block says.

    The test trials of seed s are drawn with PRNG key eval.key[0] + eval.key[1] * s.
    """
    ev = {"trials": 512, "key": [700, 1], **result["config"].get("eval", {})}
    accs = []
    for i, seed in enumerate(result["seeds"]):
        task, net, fx = network(result, i)
        if remove_adaptation:
            fx = evaluate.without_adaptation(fx)
        key = jax.random.PRNGKey(ev["key"][0] + ev["key"][1] * seed)
        accs.append(evaluate.test_accuracy(net, fx, task, key, ev["trials"]))
    return np.array(accs)
