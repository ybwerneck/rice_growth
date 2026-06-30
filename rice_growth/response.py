"""Growth response functions g(h_s) (CPU reference).

These define the plant's growth effort as a function of submerged height h_s.
Logic preserved verbatim from the original ``basemodel`` module.
"""

import numpy as np


def exp_drowning_response(x, a, k):
    if -a < x:
        return np.exp(-k * x) / np.exp(-k * (-a))
    return 0.0


def linearresponse(a, b, h):
    return lambda x: a * x + b if x > h and a * x + b > 0 else 0.0
