"""Summary statistics helpers for biomass-growth runs.

Small, dependency-light reductions used to populate ``stats.json`` dumps so a
run can be understood without re-opening the raw arrays.
"""

import numpy as np

# Classification labels emitted by ``BiomassGrowthModel.criteria``.
# NOTE: this mapping mirrors the current (ad-hoc) criteria codes and is slated
# for revision in the convention phase; kept here so dumps are self-describing.
CLASS_LABELS = {0: "Grows", 1: "Too High", 2: "Too Low", 3: "Drowns", 99: "?"}


def biomass_summary(biomass_results):
    """Distribution of final biomass across a batch of trajectories."""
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
    """Count of each classification code, with human-readable keys."""
    clasf = np.asarray(clasf)
    values, counts = np.unique(clasf, return_counts=True)
    out = {}
    for v, c in zip(values.tolist(), counts.tolist()):
        key = labels.get(v, str(v))
        out[f"{key} ({v})"] = int(c)
    return out
