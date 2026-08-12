"""Rice growth model: flooding-driven biomass dynamics for *Oryza glumipatula*.

Models a bed-forming emergent macrophyte in Amazonian floodplains and the
rate-induced tipping of its populations under changing flood pulses. Persistence
is governed by a moving *viability window* in height space rather than a static
drowning threshold. See ``reports/`` for the derivation.

Public API
----------
- ``BiomassGrowthModel`` : CPU reference model (single depth, full logic).
- ``BiomassGrowthGPU``   : CUDA subclass for large samples / multigen runs.
- ``generate_wave``      : floodplain water-level forcing D(t).
- ``growth_response``    : paper growth response g(h_s) = g_b - k*h_s (k>0).
- ``RunDump``            : reproducible, tracked run directories.

Every submodule is independently testable::

    python -m rice_growth            # run all submodule self-tests
    python -m rice_growth.response   # or one at a time
    python -m rice_growth.flood
    python -m rice_growth.model
    python -m rice_growth.stats
    python -m rice_growth.dump
    python -m rice_growth.gpu        # needs a CUDA device (.114/.115)
"""

from .response import growth_response, exp_drowning_response, linearresponse
from .flood import generate_wave
from .model import BiomassGrowthModel
from .dump import RunDump
from . import stats

# The GPU backend needs Numba (+ a CUDA device). Keep it optional so the CPU
# model and the reproducibility tooling import fine on machines without one --
# node .113 in particular has no GPU and is where most editing happens.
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
