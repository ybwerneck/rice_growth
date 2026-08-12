"""Summary statistics for biomass-growth runs.

Small, dependency-light reductions used to populate ``stats.json`` in a run
dump, so a finished run can be understood without re-opening the raw arrays.

Self-test:

    python -m rice_growth.stats
"""

import numpy as np

# Classification labels emitted by ``BiomassGrowthModel.criteria``.
# NOTE: this mapping mirrors the current (ad-hoc) criteria codes and does not
# match the paper's four classes -- see the KNOWN ISSUE in ``model.criteria``.
# Kept here so dumps stay self-describing whatever the codes end up meaning.
CLASS_LABELS = {0: "Grows", 1: "Too High", 2: "Too Low", 3: "Drowns", 99: "?"}


def biomass_summary(biomass_results):
    """Distribution of *final* biomass across a batch of trajectories.

    Expects a ``(n_trajectories, n_steps)`` array; reduces over the last column.
    """
    final = np.asarray(biomass_results)[:, -1]
    return {
        "n": int(final.shape[0]),
        "min": float(np.min(final)),
        "max": float(np.max(final)),
        "mean": float(np.mean(final)),
        "median": float(np.median(final)),
        "std": float(np.std(final)),
        "n_nonfinite": int(np.sum(~np.isfinite(final))),
    }


def classification_counts(clasf, labels=CLASS_LABELS):
    """Count of each classification code, keyed by human-readable label.

    Unknown codes fall back to their bare integer, so a criteria change cannot
    make counts silently disappear from a dump.
    """
    clasf = np.asarray(clasf)
    values, counts = np.unique(clasf, return_counts=True)
    out = {}
    for v, c in zip(values.tolist(), counts.tolist()):
        key = labels.get(v, str(v))
        out[f"{key} ({v})"] = int(c)
    return out


def main():
    """Self-test: reductions, JSON-safety, and unknown-code passthrough."""
    rng = np.random.default_rng(0)
    arr = rng.normal(size=(50, 20))

    s = biomass_summary(arr)
    final = arr[:, -1]
    assert s["n"] == 50, "n must count trajectories, not steps"
    assert np.isclose(s["min"], final.min()), "min must reduce over the final column"
    assert np.isclose(s["max"], final.max()), "max must reduce over the final column"
    assert np.isclose(s["mean"], final.mean()), "mean must reduce over the final column"
    assert s["n_nonfinite"] == 0, "clean input must report no non-finite values"
    assert all(isinstance(v, (int, float)) for v in s.values()), "summary must be JSON-safe"

    # Non-finite values are counted, not silently dropped.
    dirty = arr.copy()
    dirty[0, -1] = np.nan
    dirty[1, -1] = np.inf
    assert biomass_summary(dirty)["n_nonfinite"] == 2, "must count NaN and inf in the final column"

    # Known codes get labels; unknown codes survive as bare integers.
    counts = classification_counts(np.array([0, 0, 0, 1, 2, 2, 3, 99, 7]))
    assert counts["Grows (0)"] == 3, "known code must be labelled and counted"
    assert counts["Too Low (2)"] == 2, "known code must be labelled and counted"
    # Unknown codes fall back to str(v) as the label, so the key is "7 (7)":
    # the code is never lost, even when the label table has no entry for it.
    assert counts["7 (7)"] == 1, "unknown code must pass through carrying its integer"
    assert sum(counts.values()) == 9, "counts must be exhaustive"

    print(f"stats: OK  (summary over {s['n']} trajectories, {len(counts)} classification bins)")


if __name__ == "__main__":
    main()
