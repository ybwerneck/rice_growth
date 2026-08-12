"""Run every submodule's ``main()`` under pytest.

Each module in :mod:`rice_growth` owns a ``main()`` that verifies it standalone
(``python -m rice_growth.flood``). This wires those same self-tests into the
pytest run so CI and ``pytest`` see them too -- the self-tests are the real
assertions, this file just makes them collectable.

    pytest tests/test_submodule_selftests.py
"""

import importlib

import pytest

CPU_MODULES = ["response", "flood", "model", "stats", "dump"]


def _cuda_available():
    try:
        from numba import cuda
    except ImportError:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


@pytest.mark.parametrize("name", CPU_MODULES)
def test_submodule_selftest(name):
    mod = importlib.import_module(f"rice_growth.{name}")
    assert hasattr(mod, "main"), f"rice_growth.{name} must expose a main() self-test"
    rc = mod.main()
    assert not rc, f"rice_growth.{name}.main() reported failure (rc={rc})"


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device (expected on node .113)")
def test_gpu_selftest():
    mod = importlib.import_module("rice_growth.gpu")
    assert mod.main() == 0, "rice_growth.gpu.main() reported failure"


def test_every_submodule_has_a_selftest():
    """Guard the convention itself: a new submodule must ship a self-test.

    Deliberately enumerates the package rather than a hardcoded list, so adding
    a module without a ``main()`` fails here instead of being silently untested.
    """
    import pkgutil

    import rice_growth

    missing = []
    for info in pkgutil.iter_modules(rice_growth.__path__):
        if info.name.startswith("_"):
            continue  # __main__ is the driver, not a testable submodule
        mod = importlib.import_module(f"rice_growth.{info.name}")
        if not callable(getattr(mod, "main", None)):
            missing.append(info.name)

    assert not missing, f"submodules without a main() self-test: {', '.join(missing)}"
