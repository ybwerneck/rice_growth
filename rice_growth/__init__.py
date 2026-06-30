"""Rice growth model: flooding-driven biomass dynamics for *Oryza glumipatula*.

Models a bed-forming emergent macrophyte in Amazonian floodplains and the
rate-induced tipping of its populations under changing flood pulses. See the
accompanying paper (rice_eco) for the derivation.

Public API
----------
- ``BiomassGrowthModel`` : CPU reference model (single depth, full logic).
- ``BiomassGrowthGPU``    : GPU/CUDA subclass for large samples / multigen runs.
- ``generate_wave``       : floodplain water-level forcing D(t).
- ``growth_response`` : paper growth response g(h_s) = g_b - k*h_s (k>0).
"""

from .response import growth_response, exp_drowning_response, linearresponse
from .flood import generate_wave
from .model import BiomassGrowthModel
from .dump import RunDump
from . import stats

# The GPU backend needs Numba (+ a CUDA device). Keep it optional so the CPU
# model and the reproducibility tooling import fine on machines without it.
try:
    from .gpu import BiomassGrowthGPU
except ImportError as _gpu_err:  # pragma: no cover
    BiomassGrowthGPU = None
    _GPU_IMPORT_ERROR = _gpu_err

__all__ = [
    "growth_response",
    "exp_drowning_response",
    "linearresponse",
    "generate_wave",
    "BiomassGrowthModel",
    "BiomassGrowthGPU",
    "RunDump",
    "stats",
]
