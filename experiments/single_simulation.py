"""Single multi-generational population run vs. flood-amplitude schedule.

Dumps the population/survivor/flood-amplitude time series, a plot, and the
reproduction metadata under ``Results/single_simulation/<timestamp>/``.

Run from the repo root:

    python -m experiments.single_simulation
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rice_growth.gpu import BiomassGrowthGPU
from rice_growth.flood import generate_wave
from rice_growth.dump import RunDump

# ------------------------------
# Simulation Parameters
# ------------------------------
SEED = 0

b0 = 0.001        # Initial biomass (m)
dt = 0.01         # Time step
T = 90            # Days per generation
steps = int(T/dt)

# Flood amplitude schedule
n_gens = 100
Fa_initial = 10          # flood amplitude (m)
Fa_fixed_generations = 20
Fa_increase_per_gen = 0.1   # per generation (m)
ks = [Fa_initial]*Fa_fixed_generations + [Fa_initial + Fa_increase_per_gen*i for i in range(1, n_gens-Fa_fixed_generations+1)]

# Waterbed parameters
max_depth = 17           # waterbed depth (m)

# Density cap
density = 25000
max_per_cell = 1
cells_per_axis = int(np.ceil(np.sqrt(density)))

grid_size = 25
initial_num_plants = 100

config = {
    "b0": b0, "dt": dt, "T_days_per_gen": T, "steps": steps,
    "n_gens": n_gens, "Fa_initial": Fa_initial,
    "Fa_fixed_generations": Fa_fixed_generations,
    "Fa_increase_per_gen": Fa_increase_per_gen,
    "max_depth": max_depth, "density": density, "max_per_cell": max_per_cell,
    "grid_size": grid_size, "initial_num_plants": initial_num_plants,
    "offspring_per_survivor": 2,
}
exp = RunDump("single_simulation", config=config, seed=SEED)

# ------------------------------
# Grid for plant placement
# ------------------------------
x_coords = np.linspace(0, 1, grid_size)
y_coords = np.linspace(0, 1, grid_size)
X, Y = np.meshgrid(x_coords, y_coords)

# Function for waterbed elevation
def waterbed_profile(x):
    return max_depth - 0.8*max_depth*x  # Linear gradient

# Initial plant positions
all_positions = [(np.random.uniform(0,1), np.random.uniform(0,1)) for _ in range(grid_size**2)]
init_positions = np.random.choice(range(len(all_positions)), size=initial_num_plants, replace=False)
current_plants = [(all_positions[i], b0) for i in init_positions]

# ------------------------------
# Storage for analysis
# ------------------------------
populations = []
survivors_per_gen = []
Fa_per_gen = []

# Initialize GPU model
gpu_model = BiomassGrowthGPU(dt=dt)

# ------------------------------
# Simulation Loop
# ------------------------------
for generation in range(n_gens):
    Fa = ks[generation]
    Fa_per_gen.append(Fa)

    # Generate water level time series
    # 29 m mean level matches the Manaus gauge record; FPh is a phase
    # offset in units of the year length, not a length, so it is unscaled.
    water_levels = generate_wave(Fa, 29, 365, FPh=2400, steps=steps*(365//T))[:steps]

    # Depths for each plant
    depths = np.array([waterbed_profile(pos[0]) for pos, _ in current_plants], dtype=np.float32)
    water_levels_flat = np.tile(water_levels, (len(current_plants),1)).astype(np.float32)

    # Simulate growth
    biomasses, _, conditions = gpu_model.simulate_growth(b0, depths, water_levels_flat, steps)

    # Track survivors (condition==0 for growth)
    survivors = [pos for (pos,_), final, cond in zip(current_plants, biomasses[:,-1], conditions) if cond==0]
    survivors_per_gen.append(len(survivors))

    # Reproduce
    candidate_offspring = []
    for (pos,_), final, cond in zip(current_plants, biomasses[:,-1], conditions):
        if cond==0:
            for _ in range(2):  # offspring per survivor
                new_x = np.clip(pos[0] + np.random.normal(0,0.1), 0, 1)
                new_y = np.clip(pos[1] + np.random.normal(0,0.1), 0, 1)
                candidate_offspring.append(((new_x, new_y), b0))

    # Assign to grid cells to enforce density cap
    cell_bins = {}
    for pos, biomass in candidate_offspring:
        i = int(pos[0]*cells_per_axis)
        j = int(pos[1]*cells_per_axis)
        key = (i,j)
        cell_bins.setdefault(key, []).append((pos, biomass))

    # Apply deterministic per-cell cap
    new_plants = []
    for key, plants in cell_bins.items():
        new_plants.extend(plants[:max_per_cell])

    current_plants = new_plants
    populations.append(len(current_plants))

    if len(current_plants)==0:
        exp.log(f"Extinction at generation {generation}")
        break

# ------------------------------
# Dump time series + stats
# ------------------------------
exp.save_arrays(
    populations=np.array(populations),
    survivors_per_gen=np.array(survivors_per_gen),
    Fa_per_gen=np.array(Fa_per_gen),
)
exp.save_stats({
    "generations_run": len(populations),
    "final_population": int(populations[-1]) if populations else 0,
    "peak_population": int(max(populations)) if populations else 0,
    "extinct": bool(populations and populations[-1] == 0),
})

# ------------------------------
# Plotting Analysis
# ------------------------------
fig, ax1 = plt.subplots(figsize=(10,5))
ax1.plot(populations, color='green', label='Population size')
ax1.set_xlabel('Generation')
ax1.set_ylabel('Population')
ax2 = ax1.twinx()
ax2.plot(Fa_per_gen, color='blue', linestyle='--', label='Flood amplitude (Fa)')
ax2.set_ylabel('Flood amplitude (cm)')
fig.legend(loc='upper right')
ax1.set_title('Population and Flood Amplitude Across Generations')
exp.save_fig(fig, "population_vs_fa")
