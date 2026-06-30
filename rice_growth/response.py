"""Growth response functions g(h_s) (CPU reference).

These define the plant's growth effort as a function of submerged height h_s.
"""

import numpy as np


def growth_response(h_s, g_b, k, DT):
    """Paper growth response (Eq. 3):

        g(h_s) = g_b - k * h_s   for   DT < h_s < g_b/k,   else 0

    with k > 0 (decay coefficient). The upper bound h_s < g_b/k is exactly the
    point where g_b - k*h_s crosses zero, so it is enforced by clipping at 0.
    """
    g = g_b - k * h_s
    if DT < h_s and g > 0.0:
        return g
    return 0.0


def exp_drowning_response(x, a, k):
    if -a < x:
        return np.exp(-k * x) / np.exp(-k * (-a))
    return 0.0


def linearresponse(a, b, h):
    """Generic clipped linear response f(x) = a*x + b for x > h (else 0).

    Retained as a helper; the model now uses :func:`growth_response`, which
    states the paper's sign convention (g_b - k*h_s, k>0) directly.
    """
    return lambda x: a * x + b if x > h and a * x + b > 0 else 0.0
