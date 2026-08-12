# -*- coding: utf-8 -*-
"""Standalone demo of the base CPU model: trajectories and (h_s, h_s_dot) phase space.

Originally the ``__main__`` block of ``basemodel.py``. Dumps the two demo plots
under ``Results/demo_trajectories/<timestamp>/``.

Run from the repo root:

    python -m experiments.demo_trajectories
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rice_growth.model import BiomassGrowthModel
from rice_growth.flood import generate_wave
from rice_growth.dump import RunDump


if __name__ == "__main__":
    T = 120
    dt = 0.001
    steps = int(T / dt)
    DAYS = 90
    depths = [3.5, 9.0, 12.0]          # plant altitude A (m)
    b0 = 0.00002 * 0.5                 # initial height (m)

    exp = RunDump("demo_trajectories", config={
        "T": T, "dt": dt, "steps": steps, "DAYS": DAYS,
        "depths": depths, "b0": b0,
    })

    water_levels = generate_wave(
            10.0,               # flood amplitude (m)
            5.0,                # mean level (m)  [passed as nivel_medio]
            365,                # year length
            FPh=-40,
            steps=int(steps * (365 / DAYS)),
            effe_steps=steps
        )

    cpu_model = BiomassGrowthModel(dt=dt)
    time = np.linspace(0, T, steps)

    # ---- Single plot with all trajectories ----
    fig = plt.figure(figsize=(14, 8), dpi=150)
    for d in depths:
        cpu_results = cpu_model.simulate_growth(b0, d, water_levels, steps)
        biomass = np.array(cpu_results[0])
        depth_sub = np.array(cpu_results[1])

        plt.plot(time, biomass, linewidth=2, label=f"B(t), depth={d}")
        plt.plot(time, depth_sub, linestyle='--', linewidth=2, label=f"h_s(t), depth={d}")

    plt.plot(time, water_levels, color='black', linestyle=':', linewidth=2, label="D(t)")
    plt.xlabel("Time", fontsize=12)
    plt.ylabel("State variables", fontsize=12)
    plt.title("Biomass, Submerged Height, and Water Level Dynamics", fontsize=14)
    plt.grid(True, alpha=0.25, linestyle='--')
    plt.legend(ncol=2, fontsize=10, frameon=False)
    plt.tight_layout()
    exp.save_fig(fig, "biomass_all_trajectories")

    # ---- Phase-space: h_s vs dh_s/dt ----
    fig = plt.figure(figsize=(10, 8), dpi=150)
    for d in depths:
        cpu_results = cpu_model.simulate_growth(b0, d, water_levels, steps)
        depth_sub = np.array(cpu_results[1])
        h = np.array(cpu_results[0])
        dhs_dt = np.gradient(depth_sub, cpu_model.dt)

        plt.plot(h, dhs_dt, linewidth=2, label=f"depth={d}")

    plt.xlabel(r"Height  $h$", fontsize=12)
    plt.ylabel(r"Rate  $\dot h_s$", fontsize=12)
    plt.title(r"Phase Trajectories in $(h_s, \dot h_s)$ Space", fontsize=14)
    plt.grid(True, alpha=0.25, linestyle='--')
    plt.legend(fontsize=11, frameon=False)
    plt.tight_layout()
    exp.save_fig(fig, "hs_dhs_phase")
