from setuptools import setup, find_packages

# src-layout: the importable package lives in src/rice_growth, so that running
# from the repo root cannot accidentally import it without installing. Install
# with `pip install -e .` and the experiments/ and scripts/ trees (which are
# NOT packages -- they are runnable studies) import it like any dependency.
setup(
    name="rice_growth",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.24",
        "matplotlib>=3.7",
    ],
    extras_require={
        # The CUDA model. Kept optional so the CPU reference and the
        # reproducibility tooling install on GPU-less hosts (e.g. node .113).
        "gpu": ["numba>=0.58"],
        # Data preparation and the Bayesian amplitude study under scripts/.
        "data": ["pandas>=2.0", "pymc>=5.0", "arviz>=0.17"],
        # The pytest suite under tests/. Not required to test the package:
        # every submodule ships a dependency-free `main()` self-test, and
        # `python -m rice_growth` runs them all. See README "Testing".
        "dev": ["pytest>=7.0"],
    },
    python_requires=">=3.9",
    author="Yan Werneck",
    description=(
        "Flooding-driven biomass dynamics and rate-induced tipping for "
        "Oryza glumipatula in Amazonian floodplains"
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering",
    ],
)
