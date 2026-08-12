"""Bayesian state-space random walk on annual flood amplitude.

Fits A_t = A_{t-1} + eps_t to the observed annual amplitude series with PyMC,
giving a posterior over the interannual variability sigma. This is what supplies
a defensible *rate* of flood change for the rate-induced tipping experiments,
rather than picking a ramp by hand.

Input: data/processed/annual_amplitude.csv (build it with
``preprocess_water_levels.py`` first).

Needs the `data` extra: pip install -e ".[data]"

Run from anywhere:

    python scripts/amplitude_random_walk.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az

from pathlib import Path

# Repo-root-relative data paths, so these scripts run from anywhere.
REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "niveis_manaus.csv"
PROCESSED = REPO / "data" / "processed" / "annual_amplitude.csv"

# -------------------------------------------------------
# Load annual amplitudes
# -------------------------------------------------------

annual = pd.read_csv(PROCESSED)

amplitude = annual["amplitude"].values
years = annual["ano"].values

N = len(amplitude)

# -------------------------------------------------------
# Bayesian State-Space Random Walk
# A_t = A_{t-1} + ε_t
# -------------------------------------------------------

with pm.Model() as model:

    # Interannual variability
    sigma = pm.HalfNormal(
        "sigma",
        sigma=2
    )

    # Initial state
    A0 = pm.Normal(
        "A0",
        mu=amplitude[0],
        sigma=0.25
    )

    # Random innovations
    eps = pm.Normal(
        "eps",
        mu=0,
        sigma=sigma,
        shape=N-1
    )

    # Latent random walk
    latent = pm.Deterministic(
        "A",
        pm.math.concatenate([
            A0[None],
            A0 + pm.math.cumsum(eps)
        ])
    )

    # Observation model
    pm.Normal(
        "obs",
        mu=latent,
        sigma=0.01,      # effectively exact observations
        observed=amplitude
    )

    trace = pm.sample(
        draws=4000,
        tune=2000,
        chains=4,
        target_accept=0.95,
        random_seed=42
    )

# -------------------------------------------------------
# Posterior summary
# -------------------------------------------------------

print(az.summary(trace))

# -------------------------------------------------------
# Trace
# -------------------------------------------------------

az.plot_trace(trace, var_names=["sigma"])

plt.tight_layout()
plt.savefig("trace.png", dpi=300)

# -------------------------------------------------------
# Posterior of sigma
# -------------------------------------------------------

az.plot_posterior(
    trace,
    var_names=["sigma"],
    hdi_prob=0.95
)

plt.tight_layout()
plt.savefig("posterior_sigma.png", dpi=300)

# -------------------------------------------------------
# Latent trajectory
# -------------------------------------------------------

posterior = trace.posterior["A"]

mean = posterior.mean(("chain","draw")).values

hdi = az.hdi(
    posterior,
    hdi_prob=0.95
)["A"].values

plt.figure(figsize=(10,5))

plt.fill_between(
    years,
    hdi[:,0],
    hdi[:,1],
    alpha=0.3,
    label="95% HDI"
)

plt.plot(
    years,
    mean,
    lw=2,
    label="Posterior mean"
)

plt.scatter(
    years,
    amplitude,
    color="black",
    s=15,
    label="Observed"
)

plt.xlabel("Year")
plt.ylabel("Annual flood amplitude (m)")
plt.legend()

plt.tight_layout()
plt.savefig("latent_trajectory.png", dpi=300)

# -------------------------------------------------------
# Posterior predictive simulations
# -------------------------------------------------------

sigma_samples = trace.posterior["sigma"].values.flatten()

future = 50

plt.figure(figsize=(10,5))

plt.plot(
    years,
    amplitude,
    color="black",
    lw=2,
    label="Observed"
)

for _ in range(300):

    sigma = np.random.choice(sigma_samples)

    walk = np.zeros(future)
    walk[0] = amplitude[-1]

    for t in range(1, future):
        walk[t] = walk[t-1] + np.random.normal(0, sigma)

    plt.plot(
        np.arange(years[-1], years[-1] + future),
        walk,
        alpha=0.05,
        color="steelblue"
    )

plt.xlabel("Year")
plt.ylabel("Annual flood amplitude (m)")
plt.title("Posterior predictive random walks")

plt.tight_layout()
plt.savefig("posterior_predictive_walks.png", dpi=300)