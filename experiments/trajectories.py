# -*- coding: utf-8 -*-
"""
Driver script using the SAME parameter sets as the analytical h_s_dot figure,
but calling BiomassGrowthModel instead of redefining dynamics (paper Figs 4-5).

Dumps the trajectory and phase-space plots plus reproduction metadata under
``outputs/trajectories/<timestamp>/``.

Run from the repo root:

    python -m experiments.trajectories
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rice_growth.model import BiomassGrowthModel
from rice_growth.dump import RunDump

# =================================================
# TIME DISCRETIZATION (consistent structure)
# =================================================
T = 10
dt = 0.01
steps = int(T / dt)
time = np.linspace(0, T, steps)

# =================================================
# PARAMETER SETS (DIRECTLY MATCH ANALYTICAL FIGURE)
# =================================================

# Paper convention: k > 0 in g(h_s) = g_b - k*h_s.
# -------- Static flood (D_dot = 0) --------
param_sets_static = [
    {"g_b": 1.0, "k": 0.5, "A": 1.0, "D": 4.0, "D_dot": 0, "DT": -4},
    {"g_b": 1.0, "k": 0.5, "A": 2.0, "D": 4.0, "D_dot": 0, "DT": -4},
]

# -------- Active flooding (D_dot > 0) --------
# note: sometimes D_dot < 0 can be interesting too, but focus on rising water.
# weirdly, starting smaller leads to higher biomass, maybe because the initial
# condition is more harsh.
param_sets_dynamic = [
    {"g_b": 1.0, "k": 0.5, "A": 10.0, "D": 4.0, "D_dot": 1.5, "DT": -2, "b0": 0.025},
    {"g_b": 1.0, "k": 0.5, "A": 10.0, "D": 4.0, "D_dot": 1.5, "DT": -2, "b0": 0.02},
]

# =================================================
# INITIAL CONDITION
# =================================================
b0 = 0.001   # same role as h(0) in analytical model


def make_water(D0, D_dot, steps, dt):
    """Linear flood forcing consistent with the analytical model."""
    t = np.arange(steps) * dt
    return D0 + D_dot * t


def run_all(exp, case_name, param_sets, base_title):

    # ============================
    # 1) TRAJECTORIES
    # ============================
    fig = plt.figure(figsize=(14, 9), dpi=150)

    for p in param_sets:
        water_levels = make_water(p["D"], p["D_dot"], steps, dt)

        model = BiomassGrowthModel(
            dt=dt, f=0, gb=p["g_b"], k=p["k"], DT=p.get("DT", 0.0)
        )
        results = model.simulate_growth(p.get("b0", b0), p["A"], water_levels, steps)

        h = np.array(results[0])     # biomass / height
        h_s = np.array(results[1])   # submerged height

        label_tag = f"A={p['A']}, D0={p['D']}, Ḋ={p['D_dot']}, H0={p.get('b0', b0)}"
        plt.plot(time, h, linewidth=2, label=f"h(t) | {label_tag}")
        plt.plot(time, h_s, linestyle="--", linewidth=2, label=f"h_s(t) | {label_tag}")

    # reference water
    ref = param_sets[0]
    water_ref = make_water(ref["D"], ref["D_dot"], steps, dt)
    plt.plot(time, water_ref, color="black", linestyle=":", linewidth=2, label="D(t)")

    plt.xlabel("Time", fontsize=12)
    plt.ylabel("State variables", fontsize=12)
    plt.title(f"{base_title} — {case_name} (Trajectories)", fontsize=14)
    plt.grid(True, alpha=0.25, linestyle="--")
    plt.legend(ncol=2, fontsize=9, frameon=False)
    plt.tight_layout()
    exp.save_fig(fig, f"{case_name}_trajectories")

    # ============================
    # 2) PHASE SPACE: h_s vs ḣ_s
    # ============================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=150)
    for p in param_sets:
        water_levels = make_water(p["D"], p["D_dot"], steps, dt)

        model = BiomassGrowthModel(
            dt=dt, f=0, gb=p["g_b"], k=p["k"], DT=p.get("DT", 0.0)
        )
        results = model.simulate_growth(p.get("b0", b0), p["A"], water_levels, steps)

        h_s = np.array(results[1])
        h = np.array(results[0])
        h_s_dot = np.gradient(h_s, dt)

        label_tag = f"A={p['A']}, D0={p['D']}, Ḋ={p['D_dot']}, H0={p.get('b0', b0)}"
        ax1.plot(h, h_s_dot, linewidth=2, label=label_tag)
        ax2.plot(h, h_s_dot, linewidth=2, label=label_tag)

    ax1.set_xlabel(r"height $h$", fontsize=12)
    ax1.set_ylabel(r"Rate $\dot h_s$", fontsize=12)
    ax1.set_title(f"{base_title} — {case_name} (Phase Space)", fontsize=14)
    ax1.grid(True, alpha=0.25, linestyle="--")
    ax1.legend(fontsize=9, frameon=False)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(-1.6, 1)

    ax2.set_ylim(-1.6, 5)
    ax2.set_xlabel(r"height $h$", fontsize=12)
    ax2.set_ylabel(r"Rate $\dot h_s$", fontsize=12)
    ax2.set_title(f"{base_title} — {case_name} (Phase Space, Zoomed)", fontsize=14)
    ax2.grid(True, alpha=0.25, linestyle="--")
    ax2.legend(fontsize=9, frameon=False)

    plt.tight_layout()
    exp.save_fig(fig, f"{case_name}_phase")


# ============================================================
# SINGLE EXECUTION POINT
# ============================================================

cases = {
    # "static_flood": param_sets_static,
    "active_flood": param_sets_dynamic,
}

exp = RunDump("trajectories", config={
    "T": T, "dt": dt, "steps": steps, "b0": b0,
    "cases": {name: params for name, params in cases.items()},
})

for name, params in cases.items():
    run_all(
        exp,
        case_name=name,
        param_sets=params,
        base_title=r"Submergence Dynamics $\dot h_s=\dot h-\dot D$",
    )
