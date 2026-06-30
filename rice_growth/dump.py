"""Reproducible run tracking.

A :class:`RunDump` is a timestamped output directory that captures everything
needed to understand and reproduce a run:

- ``meta.json``   : timestamp, git commit (+dirty flag), seed, command, platform,
                    package versions.
- ``config.json`` : the run's input parameters (whatever you pass in).
- ``stats.json``  : summary statistics you record.
- ``run.log``     : timestamped log lines.
- plots (``save_fig``), arrays (``save_arrays`` -> .npz), and arbitrary JSON.

Use it at two levels:

    exp = RunDump("flood_biomass_1D", config=params, seed=0)   # experiment
    run = exp.child("model_run")                                # one model run
    run.save_arrays(biomass=b, depth=d, clasf=c)

Reproduce later from ``meta.json`` (git commit + seed) and ``config.json``.
"""

import os
import sys
import json
import random
import platform
import datetime
import subprocess

import numpy as np


def _git_info():
    def _run(args):
        return subprocess.check_output(args, stderr=subprocess.DEVNULL).decode().strip()
    try:
        return {
            "commit": _run(["git", "rev-parse", "--short", "HEAD"]),
            "dirty": bool(_run(["git", "status", "--porcelain"])),
        }
    except Exception:
        return {"commit": None, "dirty": None}


def _pkg_versions():
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("numba", "matplotlib"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    return versions


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


class RunDump:
    def __init__(self, name, base="outputs", config=None, seed=None, parent=None):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if parent is None:
            self.dir = os.path.join(base, name, ts)
        else:
            self.dir = os.path.join(parent.dir, name)
        os.makedirs(self.dir, exist_ok=True)

        self.name = name
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.meta = {
            "name": name,
            "timestamp": ts,
            "seed": seed,
            "command": " ".join([sys.executable] + sys.argv),
            "git": _git_info(),
            "platform": platform.platform(),
            "versions": _pkg_versions(),
        }
        self.save_json("meta.json", self.meta)
        if config is not None:
            self.save_config(config)

        self.log(f"run dir: {self.dir}")

    # -- paths / nesting --------------------------------------------------
    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def child(self, name, config=None):
        """A nested dump for a single model run inside this experiment."""
        return RunDump(name, config=config, parent=self)

    # -- writers ----------------------------------------------------------
    def save_json(self, fname, obj):
        with open(self.path(fname), "w") as f:
            json.dump(_to_jsonable(obj), f, indent=2)
        return self.path(fname)

    def save_config(self, config):
        return self.save_json("config.json", config)

    def save_stats(self, stats):
        return self.save_json("stats.json", stats)

    def save_arrays(self, fname="arrays.npz", **arrays):
        path = self.path(fname)
        np.savez_compressed(path, **arrays)
        return path

    def save_fig(self, fig, name, formats=("png",), dpi=200, close=True):
        paths = []
        for fmt in formats:
            p = self.path(f"{name}.{fmt}")
            fig.savefig(p, dpi=dpi, bbox_inches="tight")
            paths.append(p)
        if close:
            import matplotlib.pyplot as plt
            plt.close(fig)
        return paths

    def log(self, msg):
        line = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(line)
        with open(self.path("run.log"), "a") as f:
            f.write(line + "\n")
