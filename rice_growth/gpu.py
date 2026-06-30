"""GPU/CUDA deployment of the biomass growth model.

Numba CUDA kernel mirroring ``BiomassGrowthModel.simulate_growth`` across many
plant depths in parallel, useful for large sampling and multigenerational runs.

The kernel carries its own ``@njit`` copy of ``growth_response`` because the
CPU function in ``rice_growth.response`` cannot be called from device code.
This duplication is intentional for now (see refactor plan); both use the
paper sign convention g(h_s) = g_b - k*h_s (k>0).
"""

from numba import njit, cuda
import numpy as np

from .model import BiomassGrowthModel


@njit
def growth_response(h_s, g_b, k, DT):
    """Device copy of the paper growth response: g_b - k*h_s on DT < h_s < g_b/k."""
    g = g_b - k * h_s
    if DT < h_s and g > 0.0:
        return g
    return 0.0


@cuda.jit
def gpu_growth_kernel(
    biomass_results,
    depth_results,
    b0,
    depths,
    water_levels,
    adv,
    dt,
    gb,
    k,
    DT
):
    idx = cuda.grid(1)
    n_depths = depths.shape[0]

    if idx < n_depths:
        B = b0
        depth = depths[idx]

        for t in range(adv):
            plant_height = B
            height_sub = plant_height - water_levels[idx, t] + depth

            rate = growth_response(height_sub, gb, k, DT)
            B += B * dt * rate

            biomass_results[idx, t] = B
            depth_results[idx, t] = height_sub


class BiomassGrowthGPU(BiomassGrowthModel):

    def simulate_growth(self, b0, depths, water_levels, adv):
        # Ensure proper data types
        n_depths = len(depths)
        n_steps = water_levels.shape[1]

        depths = np.array(depths, dtype=np.float32)
        water_levels = np.array(water_levels, dtype=np.float32)

        # Allocate memory for results
        biomass_results = np.zeros((n_depths, n_steps), dtype=np.float32)
        depth_results = np.zeros((n_depths, n_steps), dtype=np.float32)

        # Configure GPU kernel execution
        threads_per_block = 256
        blocks_per_grid = (n_depths + threads_per_block - 1) // threads_per_block

        # Launch GPU kernel
        gpu_growth_kernel[blocks_per_grid, threads_per_block](
            biomass_results,
            depth_results,
            b0,
            depths,
            water_levels,
            adv,
            self.dt,
            self.gb,
            self.k,
            self.DT
        )

        return (
            biomass_results,
            depth_results,
            np.array([
                self.criteria(biomass_results[i], depth_results[i], water_levels[i])
                for i in range(len(biomass_results))
            ])
        )
