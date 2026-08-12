# -*- coding: utf-8 -*-
"""
High-Level 1D Flooding-Biomass Analysis (paper Figs 7-9).

Sweeps plant depth x flood amplitude on the GPU, classifies outcomes, and dumps
plots + stats + everything needed to reproduce the run under
``Results/flood_biomass_1D/<timestamp>/``.

Run from the repo root:

    python -m experiments.analysis_1d
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless / reproducible
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from rice_growth.gpu import BiomassGrowthGPU
from rice_growth.flood import generate_wave
from rice_growth import stats
from rice_growth.dump import RunDump

# ============================================================
# Simulation Parameters
# ============================================================

SEED = 0

b0 = 0.00005                   # Initial biomass (m)
dt = 0.01                    # Time step
T = DAYS = 90
steps = int(T / dt)

# Stabilization
stabilize_time = 200
stabilize_steps = int(stabilize_time / dt)

# Parameter grids
depth_values = np.linspace(0, 20, 50)        # Plant depth (m)
maxa_values = np.linspace(10, 18, 50)        # Flood amplitude (m)

# Wave parameters
# NOTE "period" is passed positionally as generate_wave's nivel_medio (mean
# level, m) -- the key name is historical and misleading. FPh is a phase
# offset in units of year_length, NOT a length, so it does not rescale.
wave_params = {"period": 5, "year_length": 365, "FPh": -40}

total_steps = steps + stabilize_steps

# ------------------------------------------------------------
# Open the experiment dump (records git/seed/params for reproduction)
# ------------------------------------------------------------
config = {
    "b0": b0, "dt": dt, "T_days": T, "DAYS": DAYS, "steps": steps,
    "stabilize_time": stabilize_time, "stabilize_steps": stabilize_steps,
    "total_steps": total_steps,
    "depth_values": {"start": 0, "stop": 20, "num": len(depth_values)},
    "maxa_values": {"start": 10, "stop": 18, "num": len(maxa_values)},
    "wave_params": wave_params,
    "model": "BiomassGrowthGPU",
}
exp = RunDump("flood_biomass_1D", config=config, seed=SEED)

# ============================================================
# Water Level Simulation
# ============================================================

water_levels_matrix = np.zeros(
    (len(depth_values), len(maxa_values), total_steps), dtype=np.float32
)

for i, depth in enumerate(depth_values):
    for j, maxa in enumerate(maxa_values):
        wl = generate_wave(
            maxa,
            wave_params["period"],
            wave_params["year_length"],
            FPh=wave_params["FPh"],
            steps=int(steps * (365 / DAYS)),
            effe_steps=steps,
        )
        # Stabilization tail
        tail = np.full(stabilize_steps, wl[-1], dtype=np.float32)
        water_levels_matrix[i, j] = np.concatenate([wl, tail])

# Update total simulated time
T = DAYS = DAYS + stabilize_time
steps = int(T / dt)

# ============================================================
# Flatten inputs for GPU
# ============================================================

depths_flat = np.repeat(depth_values, len(maxa_values)).astype(np.float32)
water_levels_flat = water_levels_matrix.reshape((-1, steps), order="C").astype(np.float32)

# ============================================================
# Run GPU Biomass Growth Simulation  (model-run dump)
# ============================================================

run = exp.child("model_run", config={
    "b0": b0, "dt": dt, "steps": steps,
    "n_samples": int(depths_flat.shape[0]),
    "water_levels_flat_shape": list(water_levels_flat.shape),
})

gpu_model = BiomassGrowthGPU(dt=dt, DT=-2.80)
biomass_results, depth_results, clasf = gpu_model.simulate_growth(
    b0, depths_flat, water_levels_flat, steps
)

run.save_arrays(
    biomass_results=biomass_results,
    depth_results=depth_results,
    clasf=clasf,
)
run_stats = {
    "biomass": stats.biomass_summary(biomass_results),
    "final_submerged": stats.biomass_summary(depth_results),
    "classification": stats.classification_counts(clasf),
}
run.save_stats(run_stats)
exp.save_stats(run_stats)
exp.log(f"classification counts: {run_stats['classification']}")

# ============================================================
# Plot: All Biomass Trajectories
# ============================================================

fig, ax = plt.subplots(figsize=(12, 8))
for idx in range(biomass_results.shape[0]):
    ax.plot(np.arange(steps) * dt, biomass_results[idx], alpha=0.2, color='green')
ax.set_xlabel('Time (days)')
ax.set_ylabel('Biomass')
ax.set_title('All Biomass Growth Paths')
exp.save_fig(fig, 'all_biomass_paths')

# ============================================================
# Plot: Water Levels (Min-Max-Mean)
# ============================================================

min_wl = np.min(water_levels_matrix[:, :, :steps], axis=(0, 1))
max_wl = np.max(water_levels_matrix[:, :, :steps], axis=(0, 1))
mean_wl = np.mean(water_levels_matrix[:, :, :steps], axis=(0, 1))

fig, ax = plt.subplots(figsize=(8, 6))
ax.fill_between(np.arange(steps) * dt, min_wl, max_wl, alpha=0.2, label='Water Level Range')
ax.plot(np.arange(steps) * dt, mean_wl, linestyle='--', label='Mean Water Level')
ax.set_xlabel('Time (days)')
ax.set_ylabel('Water Level (m)')
ax.set_title('Water Levels with Min-Max Range')
ax.legend()
exp.save_fig(fig, 'water_levels_shaded')

# ============================================================
# Heatmap of Final Biomass
# ============================================================

fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(
    biomass_results[:, -1].reshape((len(depth_values), len(maxa_values)), order="A"),
    origin='lower', aspect='auto',
    extent=[maxa_values[0], maxa_values[-1], depth_values[0], depth_values[-1]],
    cmap='viridis',
)
fig.colorbar(im, ax=ax, label='Final Biomass')
ax.set_xlabel('Flood Amplitude (m)')
ax.set_ylabel('Plant Depth (m)')
ax.set_title('Heatmap of Final Biomass')
exp.save_fig(fig, 'biomass_heatmap')

# ============================================================
# Classification Heatmap
# ============================================================

classes = ["Grows", "Drowns", "Too Low", "Too High", "?"]
class_values = np.arange(len(classes))
colors = ["#4ec002", "#bb0b0b", "#9b5b5b", "#7b5b5b", "#000000"]
cmap = ListedColormap(colors)
norm = BoundaryNorm(np.arange(-0.5, len(classes) + 0.5), cmap.N)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(
    clasf.reshape((len(depth_values), len(maxa_values)), order="A"),
    origin='lower', aspect='auto',
    extent=[maxa_values[0], maxa_values[-1], depth_values[0], depth_values[-1]],
    cmap=cmap, norm=norm,
)
cbar = fig.colorbar(im, ax=ax, ticks=class_values)
cbar.set_label('Classification Category')
cbar.ax.set_yticklabels(classes)
ax.set_xlabel('Flood Amplitude (m)')
ax.set_ylabel('Plant Depth (m)')
ax.set_title('Heatmap of Classification Categories')
exp.save_fig(fig, 'classification_heatmap')

# ============================================================
# Heatmap of Final Submerged Height
# ============================================================

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(
    depth_results[:, -1].reshape((len(depth_values), len(maxa_values)), order="A"),
    origin='lower', aspect='auto',
    extent=[maxa_values[0], maxa_values[-1], depth_values[0], depth_values[-1]],
    cmap='viridis',
)
fig.colorbar(im, ax=ax, label='Final Submerged Height')
ax.set_xlabel('Flood Amplitude (m)')
ax.set_ylabel('Plant Depth (m)')
ax.set_title('Heatmap of Final Height Submerged')
exp.save_fig(fig, 'final_height_heatmap')

exp.log("Simulation and plots complete.")
exp.log(f"Files saved in: {exp.dir}")
