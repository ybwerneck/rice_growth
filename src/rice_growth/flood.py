"""Floodplain water-level forcing D(t).

Produces the water-level time series the model is driven by. The forcing is a
*linear ramp* between the endpoints of the original sinusoidal seasonal signal:
the sine sets where the segment starts and ends, the ramp sets how it gets
there. This is what makes the rate of flood change an independent control knob,
which is the whole point of a rate-induced tipping study.

All levels are in METRES, matching the rest of the package and the raw gauge
record in ``data/raw/`` (whose values run 14-29 m).

Load-bearing property: the output is clipped to the physical range
``[4, 15]`` m. With the *default* ``nivel_medio=0`` the sine spans only
[-0.35, 0.35], so the clip flattens the entire series to 4 -- callers are
expected to pass a realistic ``nivel_medio`` (the Manaus gauge mean). The
self-test below pins that behavior so it cannot regress silently.

Self-test:

    python -m rice_growth.flood
"""

import numpy as np

# Physical bounds on floodplain water level, in metres. Was [400, 1500] when
# the package worked in centimetres.
LEVEL_MIN, LEVEL_MAX = 4.0, 15.0


def generate_wave(A_base=0.35, nivel_medio=0, D=365, FPh=-20, steps=120, effe_steps=-1):
    """Linear flood forcing D(t).

    Keeps the same start/end levels as the original sinusoidal forcing -- the
    endpoints are evaluated from the sine at the first and last samples of the
    returned segment -- but ramps linearly between them instead of along a sine.

    Parameters
    ----------
    A_base : float
        Flood amplitude (m).
    nivel_medio : float
        Mean water level (m) the seasonal signal oscillates about.
    D : int
        Period of the seasonal signal (days).
    FPh : float
        Flood phase offset, in the same units as ``D``.
    steps : int
        Number of samples the underlying sine is discretized over.
    effe_steps : int
        Length of the returned ramp. ``-1`` means "same as ``steps``".

    Returns
    -------
    np.ndarray
        Water levels of length ``effe_steps``, clipped to [4, 15] m.
    """
    if effe_steps == -1:
        effe_steps = steps
    T = np.linspace(0, D, steps)
    sine = nivel_medio + (A_base) * np.sin(2 * np.pi * T / D + FPh / D)

    end_idx = min(effe_steps, steps) - 1
    start, end = sine[0], sine[end_idx]
    onda = np.linspace(start, end, effe_steps)

    onda = np.clip(onda, LEVEL_MIN, LEVEL_MAX)
    return onda


def main():
    """Self-test: shape, clipping, monotonicity, and endpoint agreement."""
    # Shape contract.
    assert generate_wave(steps=120).shape == (120,), "default length must equal steps"
    assert generate_wave(steps=120, effe_steps=50).shape == (50,), "effe_steps sets output length"

    # Physical clip is always enforced.
    w = generate_wave(A_base=8.0, nivel_medio=9.0, steps=200)
    assert w.min() >= LEVEL_MIN and w.max() <= LEVEL_MAX, \
        f"output must stay within [{LEVEL_MIN}, {LEVEL_MAX}]"

    # Documented default-parameter trap: nivel_medio=0 collapses onto the floor.
    flat = generate_wave(steps=64)
    assert np.all(flat == LEVEL_MIN), \
        f"with nivel_medio=0 the clip must flatten the series to {LEVEL_MIN}"

    # The ramp is linear: a constant first difference (before clipping bites).
    w = generate_wave(A_base=3.0, nivel_medio=9.0, steps=100)
    d = np.diff(w)
    assert np.allclose(d, d[0]), "forcing must ramp linearly between endpoints"

    # Endpoints agree with the underlying sine it is derived from.
    A_base, nivel_medio, D, FPh, steps = 3.0, 9.0, 365, -20, 100
    T = np.linspace(0, D, steps)
    sine = nivel_medio + A_base * np.sin(2 * np.pi * T / D + FPh / D)
    w = generate_wave(A_base, nivel_medio, D, FPh, steps)
    assert np.isclose(w[0], np.clip(sine[0], LEVEL_MIN, LEVEL_MAX)), \
        "start must match the sine's first sample"
    assert np.isclose(w[-1], np.clip(sine[steps - 1], LEVEL_MIN, LEVEL_MAX)), \
        "end must match the sine's last sample"

    # A shorter segment ends earlier along the same sine, not at the same place.
    # Over a *full* period the sine returns to its start, so the full-length
    # ramp is flat -- it is the truncated segment that actually rises.
    short = generate_wave(A_base, nivel_medio, D, FPh, steps, effe_steps=40)
    assert np.isclose(short[-1], np.clip(sine[39], LEVEL_MIN, LEVEL_MAX)), \
        "effe_steps must re-evaluate the endpoint"
    assert np.allclose(w, w[0]), "a full-period segment must start and end at the same level"
    assert short[-1] > short[0], "a rising quarter-period segment must actually rise"

    print(f"flood: OK  (rising segment {short[0]:.2f} -> {short[-1]:.2f} m over {len(short)} steps; "
          f"full period flat at {w[0]:.2f} m; clip [{LEVEL_MIN:g}, {LEVEL_MAX:g}] m)")


if __name__ == "__main__":
    main()
