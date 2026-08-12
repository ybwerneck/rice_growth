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

    exp = RunDump("depth_amplitude_sweep", config=params, seed=0)   # experiment
    run = exp.child("model_run")                                    # one model run
    run.save_arrays(biomass=b, depth=d, clasf=c)

Load-bearing property: seeding happens *here*, in ``__init__``, at the moment
the dump is created. An experiment that seeds elsewhere -- or that creates its
dump after drawing random numbers -- records a seed in ``meta.json`` that does
not reproduce the run. Open the dump first, then draw.

Reproduce later from ``meta.json`` (git commit + seed) and ``config.json``.

Self-test:

    python -m rice_growth.dump
"""

import os
import sys
import json
import random
import platform
import datetime
import subprocess

import numpy as np

# Default root for run dumps. Matches the repo's Results/ directory, which is
# git-ignored -- see .gitignore.
DEFAULT_BASE = "Results"


def _git_info():
    def _run(args):
        return subprocess.check_output(args, stderr=subprocess.DEVNULL).decode().strip()
    try:
        return {
            "commit": _run(["git", "rev-parse", "--short", "HEAD"]),
            "dirty": bool(_run(["git", "status", "--porcelain"])),
        }
    except Exception:
        # Not a git checkout, or git unavailable. A dump without provenance is
        # still worth writing, so degrade rather than fail the run.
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
    """Recursively convert numpy scalars/arrays so ``json.dump`` accepts them."""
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
    def __init__(self, name, base=DEFAULT_BASE, config=None, seed=None, parent=None):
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


def main():
    """Self-test: dump layout, JSON-safety, nesting, and seed reproducibility."""
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp(prefix="rice_growth_dump_selftest_")
    try:
        cfg = {"dt": 0.1, "depths": np.linspace(0, 1, 4), "note": "selftest"}
        exp = RunDump("selftest", base=tmp, config=cfg, seed=1234)

        # The four standard files land where the docstring says they do.
        assert os.path.isfile(exp.path("meta.json")), "meta.json must be written on creation"
        assert os.path.isfile(exp.path("config.json")), "config.json must be written when config given"
        assert os.path.isfile(exp.path("run.log")), "run.log must be created on creation"

        # meta.json records what reproduction needs.
        meta = json.load(open(exp.path("meta.json")))
        assert meta["seed"] == 1234, "seed must be recorded"
        assert meta["name"] == "selftest", "name must be recorded"
        assert "git" in meta and "versions" in meta, "provenance fields must be present"

        # numpy values survive the JSON round-trip.
        saved_cfg = json.load(open(exp.path("config.json")))
        assert saved_cfg["depths"] == [0.0, 1 / 3, 2 / 3, 1.0], "ndarray config must serialize"

        exp.save_stats({"mean": np.float32(2.5), "n": np.int64(7), "ok": np.bool_(True)})
        stats = json.load(open(exp.path("stats.json")))
        assert stats == {"mean": 2.5, "n": 7, "ok": True}, "numpy scalars must serialize"

        # Arrays round-trip losslessly.
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        exp.save_arrays(biomass=arr)
        assert np.array_equal(np.load(exp.path("arrays.npz"))["biomass"], arr), "npz round-trip"

        # A child dump nests inside its parent rather than starting a new tree.
        child = exp.child("model_run", config={"depth": 900})
        assert child.dir == os.path.join(exp.dir, "model_run"), "child must nest under parent"
        assert os.path.isfile(child.path("config.json")), "child must write its own config"

        # Seeding happens at construction: two dumps with the same seed produce
        # the same draws. This is the property the docstring calls load-bearing.
        d1 = RunDump("seedcheck", base=tmp, seed=7)
        first = (np.random.rand(3).tolist(), random.random())
        d2 = RunDump("seedcheck", base=tmp, seed=7)
        second = (np.random.rand(3).tolist(), random.random())
        assert first == second, "same seed must reproduce both numpy and stdlib draws"

        # Logging appends rather than truncating.
        exp.log("second line")
        assert len(open(exp.path("run.log")).read().strip().splitlines()) >= 2, "log must append"

        print(f"dump: OK  (layout, json-safety, nesting, seed reproducibility; base={DEFAULT_BASE})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
