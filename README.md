# rice_growth

Flooding-driven biomass dynamics for *Oryza glumipatula*, a bed-forming emergent
macrophyte in Amazonian floodplains. The model tests **rate-induced tipping** of
plant populations under changing flood pulses; persistence is governed by a
moving **viability window** in height space rather than a static drowning
threshold. See the accompanying paper (`rice_eco`) for the derivation.

## Layout

```
rice_growth/            # the model package (import as `rice_growth`)
├── response.py         # growth response functions g(h_s)
├── flood.py            # water-level forcing D(t)  (generate_wave)
├── model.py            # BiomassGrowthModel  (CPU reference + classification)
├── gpu.py              # BiomassGrowthGPU    (Numba CUDA kernel)
├── dump.py             # RunDump: reproducible, tracked run directories
└── stats.py            # summary-statistics helpers for dumps

experiments/            # runnable studies (each opens a RunDump)
├── demo_trajectories.py   # CPU demo: trajectories + phase space
├── trajectories.py        # analytical-parameter trajectories (paper Figs 4-5)
├── analysis_1d.py         # depth x flood-amplitude sweep + heatmaps (Figs 7-9)
├── single_simulation.py   # one multi-gen population run vs flood schedule
└── multigen.py            # spatial multi-gen simulation + animation (Figs 10-12)

scratch/                # quarantined dead/duplicate scripts (not maintained)
outputs/                # generated run dumps (git-ignored)
```

## The model

Single-generation ODE (paper §2.1):

```
dh/dt = h · g(h_s),   h_s = h + A − D(t),   g(h_s) = g_b − k·h_s  clipped to 0
                                                       outside DT < h_s < g_b/k
```

- `h`  plant height (== biomass `B` in code)
- `A`  floodplain altitude at the plant's location (`depth` argument)
- `D(t)` water level / flood forcing (`water_levels`)

`BiomassGrowthGPU` runs the same dynamics across many depths in parallel and
also returns a per-plant classification from `BiomassGrowthModel.criteria`.

## Running experiments

Run from the repo root as modules (flat package, no install needed):

```bash
python -m experiments.analysis_1d
python -m experiments.demo_trajectories
python -m experiments.trajectories
python -m experiments.single_simulation     # needs a CUDA GPU
python -m experiments.multigen              # needs a CUDA GPU
```

The GPU experiments require a CUDA device (Numba CUDA). `demo_trajectories` and
`trajectories` are CPU-only.

## Reproducibility (dumps)

Every experiment opens a `RunDump`, which creates a timestamped directory under
`outputs/<experiment>/<timestamp>/` containing:

- `meta.json`   — git commit (+dirty flag), seed, command, platform, package versions
- `config.json` — the run's input parameters
- `stats.json`  — summary statistics
- `run.log`     — timestamped log
- plots (`.png`), arrays (`.npz`), and per-model-run sub-dumps (e.g. `model_run/`)

To reproduce a past run: check out the `git.commit` from its `meta.json`, reuse
the recorded `seed`, and the parameters in `config.json`.

## Report (paper)

The `rice_eco` paper is built in-house from LaTeX under `reports/`:

```
reports/
├── rice_eco_3.zip   # original first-report archive (source of v1)
├── v1/              # full first-report source (main.tex, ref.bib, all figures)
└── v2/              # clean template: same source, only the referenced figures
```

Build a version (needs TeX Live; the paper uses `biblatex` + `biber`):

```bash
cd reports/v2 && ./build.sh      # auto-detects main.tex -> main.pdf  (make also works)
```

`build.sh` uses `latexmk` if present, otherwise runs `pdflatex` + `biber` the
needed number of times. LaTeX aux files are git-ignored per version.

> Known content issue: `ref.bib` is missing the `sasayama` entry, so that
> citation in §4.2 renders broken.

## Status / known issues

Refactor-in-progress. Status of the planned "conventions" pass:

- **Signs — done.** The growth response now states the paper convention directly,
  `g(h_s) = g_b - k*h_s` with `k > 0` on `D_T < h_s < g_b/k` (`response.growth_response`,
  mirrored in the CUDA kernel). Default `k=+0.0022`. Verified behavior-preserving:
  CPU and GPU outputs are bit-identical to the pre-change runs (`array_equal`, Δ=0).
- `model.criteria` classification codes are still ad-hoc and don't yet line up with
  the paper's four classes (Persistent / Flood-limited / Shallow / Deep) or the
  label list used in `analysis_1d`.
- **Units** still mixed (`DT=-380`, water levels in cm; paper states `A`/`D_T` in m,
  `g_b` in cm/day) — needs a modeling decision, not just a rename.
- `experiments/multigen.py` unpacks two values from `simulate_growth` which
  returns three — a pre-existing bug, preserved and marked in the file.
