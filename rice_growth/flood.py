"""Floodplain water-level forcing D(t).

Logic preserved verbatim from the original ``basemodel`` module.
"""

import numpy as np


def generate_wave(A_base=35.0, nivel_medio=0, D=365, FPh=-20, steps=120, effe_steps=-1):
    if effe_steps == -1:
        effe_steps = steps
    T = np.linspace(0, D, steps)
    onda = nivel_medio + (A_base) * np.sin(2 * np.pi * T / D + FPh / D)

    onda = np.clip(onda, 400, 1500)
    return onda[:effe_steps]
