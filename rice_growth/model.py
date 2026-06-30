"""Base CPU model: single-depth biomass growth with full classification logic.

Implements the single-generation ODE  dh/dt = h * g(h_s),  with
h_s = h + A - D(t)  and the clipped linear growth response g(h_s).

Numerical logic is preserved verbatim from the original ``basemodel`` module;
only the surrounding structure (imports, packaging) has changed.
"""

import numpy as np

from .response import growth_response


class BiomassGrowthModel:
    def __init__(self, dt=0.1, f=0, k=0.0022, gb=0.22, DT=-380):
        # MULTIGEN PARAMETERS
        self.biomass_threshold = 0.3
        self.sigma_dispersion = 0.1
        self.offspring_count = 3

        # NUMERICAL PARAMETERS
        self.dt = dt

        # Paper convention (Eq. 3): g(h_s) = gb - k*h_s on DT < h_s < gb/k, k>0.
        self.gb = gb  # Basal growth coefficient g_b (cm/day)
        self.k = k    # Decay coefficient k (>0): drowning sensitivity
        self.DT = DT  # Drowning threshold D_T
        self.f = (lambda hs: growth_response(hs, self.gb, self.k, self.DT)) if f == 0 else f

    def simulate_growth(self, b0, depth, water_levels, adv):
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
        # Case 2: depth not growing
        if hs_maxrate <= 1e-3:
            return 1
        # saturation regime

        # expanding regime

        # ---- explicit unknown ----
        print("UNCLASSIFIED STATE")
        print(f"h_maxrate={h_maxrate}, hs_maxrate={hs_maxrate}, hs_last={hs_last}, threshold={threshold}")
        return 99
