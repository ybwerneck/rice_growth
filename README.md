# rice_growth

Flooding-driven biomass dynamics for *Oryza glumipatula*, a bed-forming emergent
macrophyte in Amazonian floodplains. The model tests **rate-induced tipping** of
plant populations under changing flood pulses: persistence is governed by a
moving **viability window** in height space rather than by a static drowning
threshold. See `reports/` for the derivation.

---

## Layout

```
src/rice_growth/        # the model package (installable; import as `rice_growth`)
├── response.py         # growth response g(h_s)
├── flood.py            # water-level forcing D(t)
├── model.py            # BiomassGrowthModel   (CPU reference + classification)
├── gpu.py              # BiomassGrowthGPU     (Numba CUDA kernel)
├── dump.py             # RunDump: reproducible, tracked run directories
├── stats.py            # summary statistics for dumps
└── __main__.py         # runs every submodule self-test

experiments/            # runnable studies (each opens a RunDump)
├── response_demo.py              # shape of g(h_s) and its alternatives
├── flood_wave_demo.py            # shape of the forcing D(t)
├── trajectories_demo.py          # CPU demo: trajectories + phase space
├── trajectories.py               # analytical-parameter trajectories
├── trajectories_sensitivity.py   # same parameter sets, sensitivity sweep
├── depth_amplitude_sweep.py      # depth x flood-amplitude sweep + heatmaps
├── single_simulation.py          # one multi-gen population run
├── spatial_multigen.py           # flat-field spatial multi-gen + animation
└── lake_multigen.py              # Gaussian-basin multi-gen + animation

scripts/                # data preparation and forcing estimation
├── preprocess_water_levels.py    # raw gauge record -> annual amplitude series
└── amplitude_random_walk.py      # Bayesian random walk on annual amplitude

benchmarks/             # performance comparisons
└── performance_benchmark.py      # CPU vs GPU timing

data/
├── raw/niveis_manaus.csv                 # daily Manaus gauge record (1902-2015)
└── processed/annual_amplitude.csv        # derived annual amplitude series

tests/                  # pytest suite (CPU/GPU parity, submodule self-tests)
reports/                # the paper, built in-house from LaTeX
Results/                # generated run dumps (git-ignored)
```

**Why `src/`:** the package lives under `src/` so that running from the repo
root cannot accidentally import it without installing. `experiments/`,
`scripts/` and `benchmarks/` are *not* packages -- they are runnable studies
that import `rice_growth` like any other dependency.

---

## The model

Single-generation ODE:

```
dh/dt = h · g(h_s),   h_s = h + A − D(t),   g(h_s) = g_b − k·h_s  clipped to 0
                                                     outside DT < h_s < g_b/k
```

- `h`    plant height (called biomass `B` in the code)
- `A`    floodplain altitude at the plant's location (`depth` argument)
- `D(t)` water level / flood forcing (`water_levels`)
- `g_b`  basal growth coefficient, `k` decay coefficient (k > 0), `DT` drowning threshold

The viability window is `DT < h_s < g_b/k`. Outside it the response is exactly
zero, and every classification in `model.criteria` reads off that clipping.

`BiomassGrowthGPU` runs the same dynamics across many depths in parallel (one
CUDA thread per plant) and additionally returns a per-plant classification.

---

## Install

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[gpu]"    # numba, for the CUDA model
pip install -e ".[data]"   # pandas/pymc/arviz, for scripts/
```

### MMC conda environments

Which env to use depends on whether you need the GPU. **Verified 2026-08-12:**

| Env | CPU model | CUDA kernel | Has pymc/arviz |
|---|---|---|---|
| `njit_env` | yes | **yes** | no |
| `sa_env` | yes | **yes** | no |
| `fenics-ompi` | yes | **no** — linker error | yes |
| `pinn-gpu` | yes | no — device not visible | no |

```bash
# GPU work (on node .114/.115) -- CUDA_HOME is required, see below
P=/home/yan/.conda/envs/njit_env
CUDA_HOME=$P PYTHONPATH=src $P/bin/python -m rice_growth

# Data scripts (need pymc/arviz), CPU only
/home/yan/.conda/envs/fenics-ompi/bin/python scripts/amplitude_random_walk.py
```

Two env gotchas, both pre-existing and easy to lose hours to:

- **`CUDA_HOME` must be set explicitly.** Numba finds `nvrtc` via the pip
  `nvidia-*` wheels in site-packages and then refuses to infer `CUDA_HOME`,
  so it cannot locate the env's own `libnvvm.so` and reports *no CUDA device*
  even though `cuda.detect()` sees the card. Point it at the env root.
- **`fenics-ompi` cannot compile CUDA kernels.** Its conda `libnvvm` emits
  NVVM IR that its pip-installed `nvjitlink` is too old to link
  (`nvJitLinkError: ERROR_INTERNAL`, *"may need newer version of nvJitLink"*).
  The CPU model is unaffected. Use `njit_env` for anything touching the GPU.

---

## Testing

**Every submodule is independently testable and ships its own `main()`.** This
is a project convention, not a nicety -- `tests/test_submodule_selftests.py`
enumerates the package and fails if a module is added without one.

```bash
python -m rice_growth              # run every submodule self-test
python -m rice_growth.response     # or one at a time
python -m rice_growth.flood
python -m rice_growth.model
python -m rice_growth.stats
python -m rice_growth.dump
python -m rice_growth.gpu          # needs a CUDA device
```

The self-tests need **no extra dependencies** — `python -m rice_growth` works in
any env that can import the package. `python -m rice_growth.gpu` additionally
checks the CUDA kernel against the CPU reference, so parity coverage does not
depend on a test runner being installed.

The pytest suite adds collectable versions of the same checks plus the parity
tests. It needs the `dev` extra (no MMC conda env currently has pytest):

```bash
pip install -e ".[dev]"
pytest tests/
```

GPU tests **skip** rather than fail without a CUDA device, so the CPU suite is
meaningful on a GPU-less host. Run them on a GPU node for real coverage.

---

## Where to run what

The two MMC environments have **separate filesystems** -- this repo is a
distinct clone on each side.

| Task | Where | Why |
|---|---|---|
| Editing, CPU tests, git | workstation `.113` | git 2.51, no GPU |
| GPU experiments, parity tests | workstation `.114` / `.115` | RTX 4070 Ti SUPER |
| Long batch runs | PBS cluster (`qsub`) | never run compute on a login node |

`/home` is shared NFS across `.113`/`.114`/`.115`, so this checkout is the same
tree on all three — edit on `.113`, run on `.114` with no copying. The PBS
cluster is a **separate filesystem** and needs its own clone.

Reference: full CPU+GPU suite on `.114`, `njit_env` — *6 passed, 0 failed*,
CPU/GPU worst relative deviation `2.79e-06`.

---

## Running experiments

From the repo root, as modules:

```bash
python -m experiments.trajectories_demo      # CPU only
python -m experiments.trajectories           # CPU only
python -m experiments.response_demo          # CPU only
python -m experiments.flood_wave_demo        # CPU only
python -m experiments.depth_amplitude_sweep  # needs a CUDA GPU
python -m experiments.single_simulation      # needs a CUDA GPU
python -m experiments.spatial_multigen       # needs a CUDA GPU
python -m experiments.lake_multigen          # needs a CUDA GPU
```

---

## Reproducibility (dumps)

Every experiment opens a `RunDump`, creating a timestamped directory under
`Results/<experiment>/<timestamp>/` containing:

- `meta.json`   — git commit (+dirty flag), seed, command, platform, package versions
- `config.json` — the run's input parameters
- `stats.json`  — summary statistics
- `run.log`     — timestamped log
- plots (`.png`), arrays (`.npz`), and per-model-run sub-dumps

To reproduce a past run: check out the `git.commit` from its `meta.json`, reuse
the recorded `seed`, and the parameters from `config.json`.

**Seeding happens when the dump is constructed.** Open the dump first, then
draw random numbers — an experiment that seeds elsewhere records a seed that
does not reproduce the run.

---

## Data pipeline

```bash
python scripts/preprocess_water_levels.py   # raw gauge -> annual amplitude
python scripts/amplitude_random_walk.py     # posterior over interannual sigma
```

The preprocessing step is deterministic and reproduces
`data/processed/annual_amplitude.csv` byte-for-byte from the raw record. The
random-walk fit supplies a defensible *rate* of flood change for the tipping
experiments, rather than a hand-picked ramp.

---

## Report (paper)

Built in-house from LaTeX under `reports/`:

```
reports/
├── rice_eco_3.zip   # original first-report archive (source of v1)
├── v1/              # full first-report source (main.tex, ref.bib, all figures)
└── v2/              # clean template: same source, only the referenced figures
```

```bash
cd reports/v2 && ./build.sh      # auto-detects main.tex -> main.pdf
```

`build.sh` uses `latexmk` if present, otherwise `pdflatex` + `biber`. LaTeX aux
files are git-ignored per version.

---

## Known issues

Carried over deliberately from the previous tree. This repo was assembled as a
**behavior-preserving** restructure: layout, naming, packaging and testing
changed; numerics did not. These remain open because each needs a modeling
decision, not a rename.

- **Mixed units — unresolved.** `DT` is in the hundreds (cm), water levels run
  400–1500 cm, `g_b` is cm/day, while the paper states `A`/`D_T` in metres and
  the raw gauge record in `data/raw/` is in **metres** (values 14–29). Nothing
  converts between them. Any fix changes published numbers, so it needs an
  explicit decision on the target convention.
- **`model.criteria` codes are ad-hoc.** They do not line up with the paper's
  four classes (Persistent / Flood-limited / Shallow / Deep) or with the label
  table in `stats.CLASS_LABELS`. Changing them changes every classification
  figure.
- **`spatial_multigen.py` unpacks two values** from `simulate_growth`, which
  returns three. A pre-existing bug, preserved and marked in the file.
- **`gpu.growth_response` duplicates `response.growth_response`**, because
  device code cannot call the CPU function. `tests/test_cpu_gpu_parity.py`
  pins them together; there is no structural guarantee.

---

## Provenance

Assembled from two independently drifted clones of the previous `rice_growth`
repo (the PBS cluster's and the workstation's), which shared history only up to
commit `7622fe0`.

- The package and experiment structure derive from the workstation's
  `refactor/phase1-restructure` branch.
- `experiments/lake_multigen.py` is the cluster's July 2026 `a.py`, which
  postdates that branch; its parameter choices are the newer ones.
- Files renamed from the old tree: `a.py` → `lake_multigen.py`,
  `1dAnalasys.py` → `depth_amplitude_sweep.py`, `singe_simulation.py` →
  `single_simulation.py`, `spatial-multigen.py` → `spatial_multigen.py`,
  `traj.py` → `trajectories.py`, `traj_SA.py` → `trajectories_sensitivity.py`,
  `func_demo.py` → `response_demo.py`, `wave_flood_demo.py` →
  `flood_wave_demo.py`, `perfomance_test.py` → `performance_benchmark.py`,
  `basemodel.py` → `model.py` + `response.py` + `flood.py`,
  `models_deploy.py` → `gpu.py`, `preprocess.py` →
  `preprocess_water_levels.py`, `teste.py` → `amplitude_random_walk.py`.
- Dropped: `a copy.py` (byte-identical duplicate), `flood.generatse_wave`
  (dead typo-named duplicate), `~600MB` of generated `output_*/` artifacts.
