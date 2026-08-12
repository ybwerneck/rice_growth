"""Numba CUDA implementation: many depths in parallel.

Reimplements :meth:`rice_growth.model.BiomassGrowthModel.simulate_growth` as a
CUDA kernel so a whole population (one thread per plant depth) integrates in
one launch. Used by the sweep and multi-generation experiments, where the CPU
reference would be far too slow.

Two properties are load-bearing:

1. **The kernel must agree with the CPU reference.** The device code below is a
   transcription of the same Euler recurrence, not an independent derivation.
   Agreement is only up to float32-vs-float64 precision, since the kernel casts
   its inputs to float32; ``main()`` pins that with an explicit tolerance.
2. **The device response is a duplicate of the CPU one.** ``growth_response``
   is redefined here under ``@njit`` because the pure-Python function in
   :mod:`rice_growth.response` cannot be called from device code. The
   duplication is deliberate; if you change the sign convention in one, you
   must change it in the other or the two paths silently diverge.

Requires a CUDA device. The package imports this module optionally so that the
CPU model still works on machines without one (see ``rice_growth/__init__.py``).

Self-test (needs a GPU -- run on node .114 or .115, not .113):

    python -m rice_growth.gpu
"""

from numba import njit, cuda
import numpy as np

from .model import BiomassGrowthModel


@njit
def growth_response(h_s, g_b, k, DT):
    """Device copy of the paper growth response: g_b - k*h_s on DT < h_s < g_b/k.

    Must stay numerically identical to :func:`rice_growth.response.growth_response`.
    """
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
    """One thread per plant depth; integrates that plant's full trajectory."""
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
    """CUDA-backed model. Same parameters and ``criteria`` as the CPU base class.

    Note the signature difference from the base class: ``simulate_growth`` takes
    an *array* of depths and a 2-D ``water_levels`` (one row per depth), and
    returns a third value -- the per-plant classification.
    """

    def simulate_growth(self, b0, depths, water_levels, adv):
        """Integrate one trajectory per depth.

        Returns
        -------
        (biomass_results, depth_results, classifications) : tuple of np.ndarray
            Two ``(n_depths, n_steps)`` arrays and one ``(n_depths,)`` array of
            classification codes from :meth:`BiomassGrowthModel.criteria`.
        """
        n_depths = len(depths)
        n_steps = water_levels.shape[1]

        depths = np.array(depths, dtype=np.float32)
        water_levels = np.array(water_levels, dtype=np.float32)

        biomass_results = np.zeros((n_depths, n_steps), dtype=np.float32)
        depth_results = np.zeros((n_depths, n_steps), dtype=np.float32)

        threads_per_block = 256
        blocks_per_grid = (n_depths + threads_per_block - 1) // threads_per_block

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


def main():
    """Self-test: CPU/GPU parity across a spread of depths.

    Exits non-zero with an explanation if no CUDA device is present, rather
    than passing vacuously -- a silently skipped parity test is worse than none.
    """
    import sys

    from .flood import generate_wave

    if not cuda.is_available():
        print("gpu: NO CUDA DEVICE -- cannot self-test.", file=sys.stderr)
        print("     .113 has no GPU; run this on node .114 or .115.", file=sys.stderr)
        return 1

    dev = cuda.get_current_device()
    print(f"gpu: device {dev.name.decode() if isinstance(dev.name, bytes) else dev.name}")

    # Metres throughout (see rice_growth.model's unit-convention block).
    b0, adv, dt = 0.005, 300, 0.1
    depths = np.linspace(7.0, 11.0, 64)
    wave = generate_wave(A_base=3.0, nivel_medio=9.0, steps=adv)
    water_levels = np.tile(wave, (len(depths), 1))

    gpu_model = BiomassGrowthGPU(dt=dt)
    biomass, submerged, clasf = gpu_model.simulate_growth(b0, depths, water_levels, adv)

    # Shape contract.
    assert biomass.shape == (len(depths), adv), f"biomass shape {biomass.shape}"
    assert submerged.shape == (len(depths), adv), f"submerged shape {submerged.shape}"
    assert clasf.shape == (len(depths),), f"classification shape {clasf.shape}"
    assert np.all(np.isfinite(biomass)), "GPU biomass must be finite"

    # Parity against the CPU reference, plant by plant. float32 kernel vs
    # float64 reference, so compare with a float32-appropriate tolerance.
    cpu_model = BiomassGrowthModel(dt=dt)
    worst = 0.0
    for i, depth in enumerate(depths):
        cpu_b, cpu_hs, _ = cpu_model.simulate_growth(b0, float(depth), water_levels[i], adv)
        scale = max(1.0, float(np.max(np.abs(cpu_b))))
        worst = max(worst, float(np.max(np.abs(np.asarray(cpu_b) - biomass[i]))) / scale)
        assert np.allclose(cpu_b, biomass[i], rtol=1e-4, atol=1e-4 * scale), (
            f"CPU/GPU biomass mismatch at depth index {i} (depth={depth:g})"
        )
        # atol is absolute, so it tracks the length unit: 1e-4 m here, where the
        # centimetre-era equivalent was 1e-2.
        assert np.allclose(cpu_hs, submerged[i], rtol=1e-4, atol=1e-4), (
            f"CPU/GPU submerged-height mismatch at depth index {i} (depth={depth:g})"
        )

    print(f"gpu: OK  ({len(depths)} depths x {adv} steps, worst relative deviation {worst:.2e}, "
          f"classes {sorted(set(clasf.tolist()))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
