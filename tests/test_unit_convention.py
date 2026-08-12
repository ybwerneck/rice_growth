"""The centimetre -> metre conversion must be exact, not approximate.

The package moved from centimetres to metres. That is only safe because the
dynamics are *scale-invariant*: with

    h -> h/100,  A -> A/100,  D -> D/100,  DT -> DT/100,
    g_b -> g_b   (a specific rate, 1/day),
    k   -> 100*k (1/(m*day) instead of 1/(cm*day))

the equation dh/dt = h*(g_b - k*h_s) maps onto itself. So a metre run must
reproduce the old centimetre run divided by 100, exactly, in float64.

These tests pin that. If someone rescales one parameter and forgets another,
trajectories drift and the failure shows up here rather than as quietly wrong
figures.

The one quantity that does NOT survive the transformation for free is
``model.HS_RATE_EPS``, the absolute rate threshold in ``criteria``. It is a
rate in length-units-per-step, so it had to be rescaled by hand; the
classification test below is what proves the rescaled value reproduces the
centimetre-era classifications.

    pytest tests/test_unit_convention.py
"""

import numpy as np

from rice_growth import model as model_mod
from rice_growth.model import BiomassGrowthModel
from rice_growth.flood import generate_wave, LEVEL_MIN, LEVEL_MAX

SCALE = 100.0  # centimetres per metre

# The centimetre-era parameters, kept here purely as the reference point.
CM = dict(k=0.0022, gb=0.22, DT=-280.0)
M = dict(k=0.22, gb=0.22, DT=-2.80)

DT_STEP, STEPS = 0.1, 400


def _pair(b0_m=0.005, alt_m=9.0, level_m=9.0):
    """Same physical setup expressed in each unit system."""
    cm = BiomassGrowthModel(dt=DT_STEP, **CM)
    m = BiomassGrowthModel(dt=DT_STEP, **M)
    wl_cm = np.full(STEPS, level_m * SCALE)
    wl_m = np.full(STEPS, level_m)
    r_cm = cm.simulate_growth(b0_m * SCALE, alt_m * SCALE, wl_cm, STEPS)
    r_m = m.simulate_growth(b0_m, alt_m, wl_m, STEPS)
    return (cm, m), (r_cm, r_m), (wl_cm, wl_m)


def test_parameters_are_consistently_rescaled():
    """k scales with the length unit; g_b does not; DT does."""
    assert M["gb"] == CM["gb"], "g_b is a specific rate (1/day) and must not rescale"
    assert np.isclose(M["k"], CM["k"] * SCALE), "k must scale by 100 (1/cm -> 1/m)"
    assert np.isclose(M["DT"], CM["DT"] / SCALE), "DT is a length and must divide by 100"


def test_growth_cap_is_invariant_in_physical_terms():
    """The cap g_b/k is a length: 100 cm and 1 m are the same thing."""
    cap_cm = CM["gb"] / CM["k"]
    cap_m = M["gb"] / M["k"]
    assert np.isclose(cap_cm, 100.0), f"centimetre cap should be 100 cm, got {cap_cm:g}"
    assert np.isclose(cap_m, 1.0), f"metre cap should be 1 m, got {cap_m:g}"
    assert np.isclose(cap_cm / SCALE, cap_m), "the cap must describe the same physical height"


def test_biomass_trajectory_is_scale_invariant():
    _, (r_cm, r_m), _ = _pair()
    b_cm, b_m = np.asarray(r_cm[0]), np.asarray(r_m[0])
    assert np.allclose(b_cm / SCALE, b_m, rtol=1e-12, atol=0.0), (
        "metre trajectory must equal the centimetre trajectory / 100 exactly"
    )


def test_submerged_height_is_scale_invariant():
    _, (r_cm, r_m), _ = _pair()
    hs_cm, hs_m = np.asarray(r_cm[1]), np.asarray(r_m[1])
    assert np.allclose(hs_cm / SCALE, hs_m, rtol=1e-12, atol=0.0), (
        "metre h_s must equal the centimetre h_s / 100 exactly"
    )


def test_growth_rates_are_identical_not_rescaled():
    """g is 1/day: the *rate* is the same number in both unit systems."""
    _, (r_cm, r_m), _ = _pair()
    rates_cm, rates_m = np.asarray(r_cm[2]), np.asarray(r_m[2])
    assert np.allclose(rates_cm, rates_m, rtol=1e-12, atol=0.0), (
        "specific growth rate must be unit-independent"
    )


def test_classification_is_preserved_across_the_unit_change(monkeypatch):
    """The rescaled HS_RATE_EPS must reproduce centimetre-era classifications.

    ``criteria`` compares against an absolute rate threshold, so it is the one
    place the unit change is not free. The centimetre model is evaluated with
    the old 1e-3 and the metre model with the current constant; they must agree
    on every case.
    """
    cases = [
        dict(b0_m=0.005, alt_m=9.0, level_m=9.0),    # grows
        dict(b0_m=0.005, alt_m=9.0, level_m=15.0),   # drowned
        dict(b0_m=0.005, alt_m=4.0, level_m=4.0),    # shallow
        dict(b0_m=0.02, alt_m=9.5, level_m=9.0),     # starts above the surface
    ]
    for case in cases:
        (cm, m), (r_cm, r_m), (wl_cm, wl_m) = _pair(**case)

        monkeypatch.setattr(model_mod, "HS_RATE_EPS", 1e-3)
        code_cm = cm.criteria(np.asarray(r_cm[0]), np.asarray(r_cm[1]), wl_cm)

        monkeypatch.setattr(model_mod, "HS_RATE_EPS", 1e-5)
        code_m = m.criteria(np.asarray(r_m[0]), np.asarray(r_m[1]), wl_m)

        assert code_cm == code_m, (
            f"classification changed with the unit switch for {case}: "
            f"cm gave {code_cm}, m gave {code_m}"
        )


def test_hs_rate_eps_is_the_rescaled_threshold():
    assert np.isclose(model_mod.HS_RATE_EPS, 1e-3 / SCALE), (
        "HS_RATE_EPS must be the centimetre threshold 1e-3 converted to metres"
    )


def test_flood_bounds_are_the_rescaled_physical_range():
    assert np.isclose(LEVEL_MIN, 400 / SCALE), "level floor must be 400 cm in metres"
    assert np.isclose(LEVEL_MAX, 1500 / SCALE), "level ceiling must be 1500 cm in metres"


def test_flood_forcing_is_scale_invariant():
    """Same physical wave, expressed in each unit system."""
    w_m = generate_wave(A_base=3.0, nivel_medio=9.0, steps=200, effe_steps=80)
    # Reproduce the centimetre computation directly, including its own clip.
    T = np.linspace(0, 365, 200)
    sine_cm = 900.0 + 300.0 * np.sin(2 * np.pi * T / 365 + -20 / 365)
    onda_cm = np.clip(np.linspace(sine_cm[0], sine_cm[79], 80), 400, 1500)
    assert np.allclose(onda_cm / SCALE, w_m, rtol=1e-12, atol=0.0), (
        "metre forcing must equal the centimetre forcing / 100 exactly"
    )


def test_gauge_data_is_already_in_metres():
    """The raw record is the reason metres was the right target."""
    import csv
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "annual_amplitude.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    levels = [float(r["max_level"]) for r in rows]
    assert 10.0 < min(levels) < 40.0, (
        f"gauge maxima should read as metres (10-40), got min {min(levels)}"
    )
    assert LEVEL_MIN <= np.median(levels) <= LEVEL_MAX + 15.0, (
        "gauge levels and model level bounds should now be the same order of magnitude"
    )
