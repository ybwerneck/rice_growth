import os
import random
import numpy as np
import matplotlib.pyplot as plt
from models_deploy import BiomassGrowthGPU  # Your custom CUDA model
from basemodel import generate_wave         # Wave generator function

# Parameters
grid_size = 25
x_coords = np.linspace(0, 1, grid_size)
y_coords = np.linspace(0, 1, grid_size)
X, Y = np.meshgrid(x_coords, y_coords)
all_positions = [(random.uniform(0, 1), random.uniform(0, 1)) for _ in range(grid_size * grid_size)]
max_depth =17
b0 = 0.1
dt = 0.01
T = DAYS = 90
steps = int(T / dt)
n_gens = 100
initial_num_plants = 100
ks = [10]*30 + [15]*40 + [10]*40

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# GPU model
gpu_model = BiomassGrowthGPU(dt=dt)

def grid_f(x):
    return max_depth - x * max_depth * 0.8

def run_simulation(seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    current_plants = [(pos, b0) for pos in random.sample(all_positions, initial_num_plants)]
    generation = 0
    population_counts = []

    while generation < n_gens and current_plants:
        population_counts.append(len(current_plants))
        k = ks[generation]
        water_levels = generate_wave(k, 23, 365, FPh=0, steps=steps)

        depths = np.array([grid_f(pos[0]) for pos, _ in current_plants], dtype=np.float32)
        water_levels_flat = np.tile(water_levels, (len(current_plants), 1)).astype(np.float32)

        biomasses, _, conditions = gpu_model.simulate_growth(b0, depths, water_levels_flat, steps)

        # Reproduction logic
        density = 25000
        max_per_cell = 1
        total_cells = int(density / max_per_cell)
        cells_per_axis = int(np.ceil(np.sqrt(total_cells)))
        cells_x = cells_y = cells_per_axis

        candidate_offspring = []
        for (pos, _), final_biomass, condition in zip(current_plants, biomasses[:, -1], conditions):
            if condition == 0:
                for _ in range(2):
                    new_x = pos[0] + np.random.normal(0, 0.1)
                    new_y = pos[1] + np.random.normal(0, 0.1)
                    new_x = np.clip(new_x, 0, 1)
                    new_y = np.clip(new_y, 0, 1)
                    candidate_offspring.append(((new_x, new_y), b0))

        cell_bins = {}
        for pos, biomass in candidate_offspring:
            i = int(pos[0] * cells_x)
            j = int(pos[1] * cells_y)
            key = (i, j)
            if key not in cell_bins:
                cell_bins[key] = []
            cell_bins[key].append((pos, biomass))

        new_plants = []
        for key, plants in cell_bins.items():
            selected = plants[:max_per_cell]
            new_plants.extend(selected)

        if not new_plants:
            break

        current_plants = new_plants
        generation += 1

    return population_counts

# Run multiple simulations
NUM_RUNS = 10
all_population_counts = []

for run_id in range(NUM_RUNS):
    counts = run_simulation(seed=run_id)
    all_population_counts.append(counts)

# Post-processing
max_len = max(len(run) for run in all_population_counts)
data = np.full((NUM_RUNS, max_len), np.nan)

for i, run in enumerate(all_population_counts):
    data[i, :len(run)] = run

mean_pop = np.nanmean(data, axis=0)
min_pop = np.nanmin(data, axis=0)
max_pop = np.nanmax(data, axis=0)

# Plot
plt.figure(figsize=(10, 6))
x = np.arange(max_len)
plt.fill_between(x, min_pop, max_pop, color='lightgray', label='Min-Max Range')
plt.plot(x, mean_pop, color='green', linewidth=2, label='Mean Population')
plt.title("Population Over Generations (Multiple Runs)")
plt.xlabel("Generation")
plt.ylabel("Population Size")
plt.yscale('log')
plt.legend()
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig(f"{output_dir}/population_multi_run_summary.png", dpi=300)
plt.show()
