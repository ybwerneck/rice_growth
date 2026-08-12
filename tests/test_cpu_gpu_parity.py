"""CPU/GPU parity: the CUDA kernel must reproduce the reference model.

:mod:`rice_growth.gpu` is a hand transcription of the Euler recurrence in
:mod:`rice_growth.model`, not a derivation from it, so nothing but a test keeps
the two from drifting apart. Every experiment that matters runs on the GPU
path; the CPU path is what the paper's equations were checked against. If these
disagree, the published figures do not correspond to the documented model.

Agreement is only up to float32-vs-float64: the kernel casts its inputs to
float32, the reference integrates in float64.

    pytest tests/test_cpu_gpu_parity.py

Skips (does not fail) without a CUDA device, so the CPU-only suite still runs
on node .113. Run it on .114/.115 for real coverage.
"""

import numpy as np
import pytest

from rice_growth.model import BiomassGrowthModel
from rice_growth.flood import generate_wave


def _cuda_available():
    try:
        from numba import cuda
    except ImportError:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


requires_cuda = pytest.mark.skipif(
    not _cuda_available(), reason="no CUDA device (expected on node .113)"
)

# Metres throughout (see rice_growth.model's unit-convention block).
B0, ADV, DT = 0.005, 300, 0.1


def _setup(n_depths=32):
    depths = np.linspace(7.0, 11.0, n_depths)
    wave = generate_wave(A_base=3.0, nivel_medio=9.0, steps=ADV)
    return depths, np.tile(wave, (n_depths, 1))


@requires_cuda
def test_biomass_matches_cpu_reference():
    from rice_growth.gpu import BiomassGrowthGPU

    depths, water_levels = _setup()
    biomass, _, _ = BiomassGrowthGPU(dt=DT).simulate_growth(B0, depths, water_levels, ADV)

    cpu = BiomassGrowthModel(dt=DT)
    for i, depth in enumerate(depths):
        expected, _, _ = cpu.simulate_growth(B0, float(depth), water_levels[i], ADV)
        scale = max(1.0, float(np.max(np.abs(expected))))
        assert np.allclose(expected, biomass[i], rtol=1e-4, atol=1e-4 * scale), (
            f"biomass diverged at depth {depth:g}"
        )


@requires_cuda
def test_submerged_height_matches_cpu_reference():
    from rice_growth.gpu import BiomassGrowthGPU

    depths, water_levels = _setup()
    _, submerged, _ = BiomassGrowthGPU(dt=DT).simulate_growth(B0, depths, water_levels, ADV)

    cpu = BiomassGrowthModel(dt=DT)
    for i, depth in enumerate(depths):
        _, expected, _ = cpu.simulate_growth(B0, float(depth), water_levels[i], ADV)
        assert np.allclose(expected, submerged[i], rtol=1e-4, atol=1e-4), (
            f"submerged height diverged at depth {depth:g}"
        )


@requires_cuda
def test_device_response_matches_cpu_response():
    """The duplicated device response must be numerically identical to the CPU one.

    This is the duplication flagged in ``rice_growth.gpu``'s docstring: two
    copies of the same equation that nothing else forces to agree.
    """
    from rice_growth.gpu import growth_response as device_response
    from rice_growth.response import growth_response as cpu_response

    g_b, k, DT_ = 0.22, 0.22, -2.80
    for h_s in np.linspace(-4.0, 2.0, 501):
        assert device_response(float(h_s), g_b, k, DT_) == cpu_response(float(h_s), g_b, k, DT_), (
            f"device/CPU response disagree at h_s={h_s:g}"
        )


@requires_cuda
def test_classification_shape_and_domain():
    from rice_growth.gpu import BiomassGrowthGPU

    depths, water_levels = _setup()
    _, _, clasf = BiomassGrowthGPU(dt=DT).simulate_growth(B0, depths, water_levels, ADV)

    assert clasf.shape == (len(depths),)
    # -1/-2 are the guard-rail codes; seeing one here means the run went numerically
    # bad rather than producing a real classification.
    assert not np.any(clasf == -1), "numerical instability reported by criteria"
    assert not np.any(clasf == -2), "invalid k reported by criteria"
