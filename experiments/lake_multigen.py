"""Spatial multi-generation population dynamics over a Gaussian lake basin.

The richest of the multi-generation experiments: plants are seeded across an
idealised circular lake, each generation is integrated on the GPU, survivors
disperse, and the population is tracked across generations under a rising
flood-forcing schedule. Produces the pulse schedule, per-generation spatial
frames, an animated GIF, and a multi-run population envelope.

Distinct from ``spatial_multigen.py``: that one runs a *flat* depth field with
a single flood wave, this one has bathymetry (a Gaussian basin), a
stabilisation phase before generation 0, and a generation-varying forcing k.

Provenance: this is the July 2026 revision that lived on the PBS cluster as
``a.py``. It postdates the phase-1 restructure, so its parameter choices (the
linear ``ks`` ramp below, and the 1000 cm basin rim in ``depth_f``) are the
newer ones and are carried over verbatim.

Run from the repo root (needs a CUDA GPU -- node .114 or .115):

    python -m experiments.lake_multigen
"""

import os
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: this runs over SSH on a compute node
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from rice_growth.gpu import BiomassGrowthGPU
from rice_growth.flood import generate_wave
from rice_growth.dump import RunDump


def build_pulses(n_gens, default, pulses):
    """Step-pulse forcing schedule: ``default`` everywhere, overridden on spans.

    Not on the active path -- the July revision replaced the pulse schedule
    with the linear ramp assigned to ``ks`` below. Retained because it is the
    alternative schedule the pulse-response runs used, and swapping between the
    two is a one-line change (see the PULSE SCHEDULE block).
    """
    ks = np.full(n_gens, default, dtype=float)
    for start, end, value in pulses:
        ks[start:end] = value
    return ks


# ============================================================
# Parameters
# ============================================================

grid_size = 25

b0 = 0.00002    # initial height (m)
dt = 0.01
T = 90
steps = int(T / dt)

Plot = True
initial_num_plants = 100


# -----------------------------
# Stabilization
# -----------------------------
stabilize_time = 20
stabilize_steps = int(stabilize_time / dt)
total_steps = steps + stabilize_steps

# ------------------------------------------------------------
# Run dump. Note seed=None deliberately: every run reseeds itself
# with its own run_id (see the NUM_RUNS loop), so the script is already
# reproducible per run and a global seed here would be misleading.
# ------------------------------------------------------------
dump = RunDump("lake_multigen", seed=None, config={
    "grid_size": grid_size,
    "b0": b0,
    "dt": dt,
    "T": T,
    "steps": steps,
    "stabilize_time": stabilize_time,
    "stabilize_steps": stabilize_steps,
    "total_steps": total_steps,
    "initial_num_plants": initial_num_plants,
    "seeding": "per-run: seed = run_id",
})
output_dir = dump.dir
frame_dir = dump.path("frames")
os.makedirs(frame_dir, exist_ok=True)

# ============================================================
# Build flood schedule
# ============================================================

density = 2000
max_per_cell = 1
total_cells = int(density / max_per_cell)
cells_per_axis = int(np.ceil(np.sqrt(total_cells)))

pulses = [(20, 25, 14) for i in range(1,2)]   # amplitude (m)
n_gens = 40

ks = [0 + 55*(n//3)/n_gens for n in range(n_gens)]   # flood amplitude (m)

plt.figure(figsize=(8, 4))
plt.plot(np.arange(n_gens), ks, linewidth=2)
plt.xlabel("Generation")
plt.ylabel("$C_f$ (m)")
plt.title("Environmental Forcing (Pulse Schedule)")
plt.grid(True, linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pulse_schedule.png"), dpi=300)
plt.close()

# ============================================================
# GPU Model
# ============================================================

gpu_model = BiomassGrowthGPU(dt=dt)

# ============================================================
# Depth field: idealized circular Gaussian lake
# ============================================================

x_coords = np.linspace(0, 1, grid_size)
y_coords = np.linspace(0, 1, grid_size)
X, Y = np.meshgrid(x_coords, y_coords)

lake_center = (0.5, 0.5)
max_depth = 10.0    # basin depth (m)
sigma = 0.5

def depth_f(x, y):
    r2 = (x - lake_center[0])**2 + (y - lake_center[1])**2
    return 10 - max_depth * np.exp(-r2 / (2 * sigma**2))

depth_grid = depth_f(X, Y)

# ============================================================
# All candidate positions
# ============================================================

all_positions = list(zip(X.ravel(), Y.ravel()))

# ============================================================
# Single simulation
# ============================================================

def run_simulation(run_id, seed=None):

    Plot_local = True if run_id == 0 else False

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    current_plants = [
        (pos, b0)
        for pos in random.sample(all_positions, initial_num_plants)
    ]

    generation = 0
    population_counts = []

    while generation < n_gens and current_plants:

        population_counts.append(len(current_plants))

        k = ks[generation]

        # ----------------------------------------------------
        # Water dynamics
        # ----------------------------------------------------
        water_levels = generate_wave(
            k, 5, 365,
            FPh=-40,
            steps=int(steps * (365 / T)),
            effe_steps=steps
        )

        # Stabilization tail
        last_val = water_levels[-1]
        tail = np.full(stabilize_steps, last_val, dtype=np.float32)
        water_levels = np.concatenate([water_levels, tail])

        # ----------------------------------------------------

        depths = np.array(
            [depth_f(pos[0], pos[1]) for pos, _ in current_plants],
            dtype=np.float32
        )

        water_levels_flat = np.tile(
            water_levels, (len(current_plants), 1)
        ).astype(np.float32)

        biomasses, _, conditions = gpu_model.simulate_growth(
            b0, depths, water_levels_flat, total_steps
        )

        # ----------------------------------------------------
        # Spatial plot
        # ----------------------------------------------------
        if Plot_local and generation % 2 == 0:
            plt.figure(figsize=(8, 6))
            plt.imshow(
                depth_grid,
                origin="lower",
                extent=[0, 1, 0, 1],
                cmap="Blues"
            )
            plt.colorbar(label="Altiltude (m)")

            xs = [pos[0] for pos, _ in current_plants]
            ys = [pos[1] for pos, _ in current_plants]

            plt.scatter(
                xs, ys,
                s=30,
                c="green",
                edgecolors="black",
                linewidths=0.5,
                label="Plants"
            )

            class_colors = {1: "red", 2: "orange", 3: "purple"}
            flagged = {}

            for (pos, _), classific in zip(current_plants, conditions):
                if classific != 0:
                    flagged.setdefault(classific, []).append(pos)

            for classific, positions in flagged.items():
                xs = [p[0] for p in positions]
                ys = [p[1] for p in positions]
                print(classific, len(positions))
                plt.scatter(
                    xs,
                    ys,
                    s=40,
                    facecolors="none",
                    edgecolors=class_colors.get(classific, "black"),
                    linewidths=2.0,
                    label=f"Morta {classific}"
                )

            plt.title(
                f"Run {run_id} – Generation {generation} "
                f"(N = {len(current_plants)})"
            )
            plt.xlabel("x")
            plt.ylabel("y")
            plt.legend()
            plt.tight_layout()

            frame_path = os.path.join(
                frame_dir,
                f"run{run_id:02d}_gen{generation:03d}.png"
            )
            plt.savefig(frame_path, dpi=300)
            plt.close()

        # ----------------------------------------------------
        # Reproduction and spatial exclusion
        # ----------------------------------------------------

        candidate_offspring = []

        for (pos, _), final_biomass, condition in zip(
            current_plants, biomasses[:, -1], conditions
        ):
            if condition == 0:
                for _ in range(2):
                    new_x = np.clip(pos[0] + np.random.normal(0, 0.1), 0, 1)
                    new_y = np.clip(pos[1] + np.random.normal(0, 0.1), 0, 1)
                    candidate_offspring.append(((new_x, new_y), b0))

        cell_bins = {}
        for pos, biomass in candidate_offspring:
            i = int(pos[0] * cells_per_axis)
            j = int(pos[1] * cells_per_axis)
            key = (i, j)
            cell_bins.setdefault(key, []).append((pos, biomass))

        new_plants = []
        for plants in cell_bins.values():
            new_plants.extend(plants[:max_per_cell])

        if not new_plants:
            break

        current_plants = new_plants
        generation += 1

    return population_counts

# ============================================================
# Multiple runs
# ============================================================

NUM_RUNS = 10
all_population_counts = []

for run_id in range(NUM_RUNS):
    counts = run_simulation(run_id=run_id, seed=run_id)
    all_population_counts.append(counts)

# ============================================================
# Population statistics
# ============================================================

max_len = max(len(run) for run in all_population_counts)
data = np.full((NUM_RUNS, max_len), np.nan)

for i, run in enumerate(all_population_counts):
    data[i, :len(run)] = run

mean_pop = np.nanmean(data, axis=0)
min_pop = np.nanmin(data, axis=0)
max_pop = np.nanmax(data, axis=0)

# ============================================================
# Plot and save population curve
# ============================================================

plt.figure(figsize=(10, 6))
x = np.arange(max_len)

plt.fill_between(x, min_pop, max_pop, color="lightgray", label="Min–Max range")
plt.plot(x, mean_pop, color="green", linewidth=2, label="Mean population")

plt.xlabel("Generation")
plt.ylabel("Population size")
plt.yscale("log")
plt.title("Population Over Generations (Multiple Runs)")
plt.legend()
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig(f"{output_dir}/population_multi_run_summary.png", dpi=300)
plt.close()

# ============================================================
# Optional: assemble frames into a GIF
# ============================================================

if Plot:
    frame_files = sorted(
        f for f in os.listdir(frame_dir) if f.endswith(".png")
    )

    if len(frame_files) > 0:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.axis("off")
        img = ax.imshow(plt.imread(os.path.join(frame_dir, frame_files[0])))

        def update(frame_idx):
            img.set_array(
                plt.imread(os.path.join(frame_dir, frame_files[frame_idx]))
            )
            return [img]

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=len(frame_files),
            interval=500,
            blit=True
        )

        ani.save(
            os.path.join(output_dir, "population_dynamics.gif"),
            writer="pillow",
            fps=2
        )
        plt.close()
