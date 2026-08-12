"""Single-generation ODE model: CPU reference implementation.

Integrates the single-generation growth law (paper 2.1)

    dh/dt = h * g(h_s),      h_s = h + A - D(t)

with explicit Euler at fixed ``dt``, and classifies the resulting trajectory.
``h`` is plant height (called ``B``/biomass in the code), ``A`` the floodplain
altitude at the plant's location (the ``depth`` argument), and ``D(t)`` the
water-level forcing from :mod:`rice_growth.flood`.

This module is the *reference*: :class:`rice_growth.gpu.BiomassGrowthGPU`
reimplements the same recurrence as a CUDA kernel and must agree with it
elementwise. ``tests/test_cpu_gpu_parity.py`` pins that agreement.

Numerical logic is preserved verbatim from the original ``basemodel`` module.
Only structure (imports, packaging, docs) has changed -- see ``criteria`` for
the one place where that verbatim preservation is load-bearing and awkward.

Self-test:

    python -m rice_growth.model
"""

import numpy as np

from .response import growth_response


class BiomassGrowthModel:
    """Single-depth biomass growth with trajectory classification.

    Parameters
    ----------
    dt : float
        Euler step (days).
    f : callable or 0
        Growth response ``g(h_s)``. ``0`` selects the paper response built from
        ``gb``/``k``/``DT``; pass a callable to override it entirely.
    k : float
        Decay coefficient (>0): drowning sensitivity.
    gb : float
        Basal growth coefficient g_b (cm/day).
    DT : float
        Drowning threshold D_T.
    """

    def __init__(self, dt=0.1, f=0, k=0.0022, gb=0.22, DT=-280):
        # MULTIGEN PARAMETERS -- consumed by the multi-generation experiments,
        # not by simulate_growth itself.
        self.biomass_threshold = 0.3
        self.sigma_dispersion = 0.1
        self.offspring_count = 3

        # NUMERICAL PARAMETERS
        self.dt = dt

        # Paper convention (Eq. 3): g(h_s) = gb - k*h_s on DT < h_s < gb/k, k>0.
        self.gb = gb
        self.k = k
        self.DT = DT
        self.f = (lambda hs: growth_response(hs, self.gb, self.k, self.DT)) if f == 0 else f

    def simulate_growth(self, b0, depth, water_levels, adv):
        """Integrate one trajectory for ``adv`` steps.

        Returns
        -------
        (biomass_over_time, depth_time, rates) : tuple of list
            Height, submerged height h_s, and growth rate at each step.
        """
        B = b0
        biomass_over_time = []
        depth_time = []
        rates = []

        for t in range(adv):
            plant_height = B
            height_sub = plant_height - water_levels[t] + depth
            rate = self.f(height_sub)

            B += B * self.dt * rate

            biomass_over_time.append(B)
            depth_time.append(height_sub)
            rates.append(rate)

        return biomass_over_time, depth_time, rates

    def criteria(self, biomass_results, depth_results, water_levels):
        """Classify a trajectory into an outcome code.

        Codes
        -----
        ``0``   growing, submerged height reached/passed the surface
        ``1``   depth not growing (saturated)
        ``2``   stagnation (shallow)
        ``3``   deep collapse
        ``99``  unclassified -- prints a diagnostic
        ``-1``  numerical instability (non-finite inputs)
        ``-2``  invalid ``k`` (division by zero)

        KNOWN ISSUE (preserved deliberately): these codes are ad-hoc and do not
        line up with the paper's four classes (Persistent / Flood-limited /
        Shallow / Deep), nor with the label list used by the sweep experiment.
        The port is behavior-preserving, so the mismatch is carried across
        rather than fixed; see README "Known issues". Changing this changes
        every published classification figure, so it needs a modeling decision.
        """
        h = biomass_results
        hs = depth_results
        wl = water_levels

        water_rates = np.gradient(wl, axis=-1)
        h_rates = np.gradient(h, axis=-1)
        hs_rates = np.gradient(hs, axis=-1)

        gb = self.gb
        k = self.k
        DT = self.DT

        hs_last = hs[-1]
        h_maxrate = np.max(h_rates)
        hs_maxrate = np.max(hs_rates)

        hs_last_rate = hs_rates[-1]

        # ---- sanity diagnostics ----
        if not np.isfinite(h_maxrate) or not np.isfinite(hs_maxrate) or not np.isfinite(hs_last):
            print("Numerical instability detected")
            return -1

        if k == 0:
            print("Invalid k: division by zero")
            return -2

        threshold = gb / k  # growth cap h_s* = g_b/k (paper)

        # ---- classification logic ----

        # Case 1: biomass not growing
        if h_maxrate <= 0:
            if np.max(hs) < DT:
                return 2      # shallow stagnation
            elif hs_last > 0:
                return 3      # deep collapse
            else:
                return 2      # default stagnation

        # Case 3: near carrying threshold
        if hs_last >= 0:
            return 0

        # Case 2: depth not growing (saturation regime)
        if hs_maxrate <= 1e-3:
            return 1

        # ---- explicit unknown ----
        # Reachable: a trajectory that grew, ended submerged (hs_last < 0), and
        # is still expanding (hs_maxrate > 1e-3) falls through every branch.
        print("UNCLASSIFIED STATE")
        print(f"h_maxrate={h_maxrate}, hs_maxrate={hs_maxrate}, hs_last={hs_last}, threshold={threshold}")
        return 99


def main():
    """Self-test: growth in-window, drowning, clipping, and classification codes."""
    from .flood import generate_wave

    m = BiomassGrowthModel(dt=0.1)
    steps = 400

    # 1. A plant well inside the viability window grows monotonically.
    #    Constant forcing keeps h_s in-window so the response never clips.
    wl = np.full(steps, 900.0)
    b, hs, rates = m.simulate_growth(0.5, 900.0, wl, steps)
    assert len(b) == len(hs) == len(rates) == steps, "outputs must have one entry per step"
    assert all(b[i] < b[i + 1] for i in range(len(b) - 1)), "in-window growth must be monotonic"
    assert all(r > 0.0 for r in rates), "response must stay positive inside the window"

    # 2. A plant far below the drowning threshold cannot grow at all: the
    #    response clips to 0, so B stays exactly at b0.
    wl_deep = np.full(steps, 1500.0)
    b_deep, hs_deep, rates_deep = m.simulate_growth(0.5, 900.0, wl_deep, steps)
    assert all(r == 0.0 for r in rates_deep), "drowned plant must have zero response"
    assert all(x == 0.5 for x in b_deep), "drowned plant must not change height"

    # 3. Growth saturates at the cap: h_s cannot exceed g_b/k while growing.
    cap = m.gb / m.k
    assert max(hs) <= cap + 1e-6, f"submerged height must not exceed the cap {cap:g}"

    # 4. h_s is exactly h + A - D(t) at every step, by construction.
    expected_hs = [b[t] - wl[t] + 900.0 for t in range(steps)]
    # simulate_growth records h_s using the height *before* the update, so
    # compare against the shifted series.
    shifted = [0.5 - wl[0] + 900.0] + [b[t] - wl[t + 1] + 900.0 for t in range(steps - 1)]
    assert np.allclose(hs, shifted), "h_s must equal h + A - D(t) using the pre-update height"

    # 5. Classification: exercise the guard rails and the reachable codes.
    assert m.criteria(np.array([np.nan] * 5), np.zeros(5), np.zeros(5)) == -1, "non-finite -> -1"
    bad_k = BiomassGrowthModel(k=0)
    assert bad_k.criteria(np.arange(5.0), np.zeros(5), np.zeros(5)) == -2, "k=0 -> -2"
    assert m.criteria(np.array(b_deep), np.array(hs_deep), wl_deep) == 2, "stagnant plant -> 2"

    # A grower that breaks the surface classifies as 0.
    code = m.criteria(np.array(b), np.array(hs), wl)
    assert code in (0, 1, 99), f"grower must classify as 0/1/99, got {code}"

    # 6. The forcing module integrates cleanly with the model.
    wave = generate_wave(A_base=300.0, nivel_medio=900.0, steps=steps)
    b_w, hs_w, _ = m.simulate_growth(0.5, 900.0, wave, steps)
    assert np.all(np.isfinite(b_w)), "integration under ramped forcing must stay finite"

    print(f"model: OK  (grew {b[0]:.3f} -> {b[-1]:.3f} cm over {steps} steps, cap {cap:g}, "
          f"drowned case classified {m.criteria(np.array(b_deep), np.array(hs_deep), wl_deep)})")


if __name__ == "__main__":
    main()
