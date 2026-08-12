"""Run every submodule self-test.

    python -m rice_growth

Each submodule owns a ``main()`` that verifies it in isolation; this driver
just runs them all and reports which passed. The GPU test is reported
separately because it legitimately cannot pass without a CUDA device -- it is
counted as SKIP on a GPU-less host (.113) but as a FAIL if a device is present
and parity is broken.
"""

import sys
import traceback

# (module path, human label, requires_gpu)
MODULES = [
    ("rice_growth.response", "response", False),
    ("rice_growth.flood", "flood", False),
    ("rice_growth.model", "model", False),
    ("rice_growth.stats", "stats", False),
    ("rice_growth.dump", "dump", False),
    ("rice_growth.gpu", "gpu", True),
]


def _gpu_available():
    try:
        from numba import cuda
    except ImportError:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def main():
    import importlib

    has_gpu = _gpu_available()
    failed, skipped, passed = [], [], []

    for modpath, label, needs_gpu in MODULES:
        if needs_gpu and not has_gpu:
            print(f"SKIP  {label}: no CUDA device on this host")
            skipped.append(label)
            continue
        try:
            mod = importlib.import_module(modpath)
            rc = mod.main()
            if rc:  # non-zero return means the module reported failure
                failed.append(label)
        except Exception:
            print(f"FAIL  {label}:", file=sys.stderr)
            traceback.print_exc()
            failed.append(label)
        else:
            passed.append(label)

    print()
    print(f"{len(passed)} passed, {len(failed)} failed, {len(skipped)} skipped")
    if skipped:
        print(f"  skipped: {', '.join(skipped)}  (run on node .114/.115 for GPU coverage)")
    if failed:
        print(f"  failed:  {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
