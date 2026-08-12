"""Growth response functions g(h_s).

The growth response converts a plant's *submerged height* h_s into a specific
growth rate. It is the only place the paper's sign convention is stated for the
CPU path; the CUDA kernel in :mod:`rice_growth.gpu` carries a device-side copy
that must be kept numerically identical to :func:`growth_response`.

Load-bearing property: ``growth_response`` is clipped to exactly zero outside
the viability window ``DT < h_s < g_b/k``. Every classification in
:meth:`rice_growth.model.BiomassGrowthModel.criteria` reads off that clipping,
so widening or softening the window changes run classifications, not just rates.

Self-test:

    python -m rice_growth.response
"""

import numpy as np


def growth_response(h_s, g_b, k, DT):
    """Paper growth response (Eq. 3):

        g(h_s) = g_b - k * h_s   for   DT < h_s < g_b/k,   else 0

    with k > 0 (decay coefficient). The upper bound h_s < g_b/k is exactly the
    point where g_b - k*h_s crosses zero, so it is enforced by clipping at 0
    rather than by a separate comparison.
    """
    g = g_b - k * h_s
    if DT < h_s and g > 0.0:
        return g
    return 0.0


def exp_drowning_response(x, a, k):
    """Exponential drowning alternative to the linear response.

    Not used by :class:`~rice_growth.model.BiomassGrowthModel`; retained as a
    documented alternative for response-shape comparisons (see
    ``experiments/response_demo.py``).
    """
    if -a < x:
        return np.exp(-k * x) / np.exp(-k * (-a))
    return 0.0


def linearresponse(a, b, h):
    """Generic clipped linear response ``f(x) = a*x + b`` for ``x > h``, else 0.

    Returns a *callable*, unlike the other two functions in this module, which
    return values. Retained because ``BiomassGrowthModel`` accepts an arbitrary
    ``f`` and this is the constructor for one; the default path uses
    :func:`growth_response`, which states the paper convention directly.
    """
    return lambda x: a * x + b if x > h and a * x + b > 0 else 0.0


def main():
    """Self-test: viability window, clipping, and the g_b/k crossing."""
    # Metre convention (see rice_growth.model): k is in 1/(m*day), DT in m.
    g_b, k, DT = 0.22, 0.22, -2.80
    cap = g_b / k  # h_s* = 1.0 m for these defaults

    # Inside the window the response is exactly the affine form.
    for h_s in (-2.79, -1.0, 0.0, 0.5, 0.99):
        expected = g_b - k * h_s
        got = growth_response(h_s, g_b, k, DT)
        assert np.isclose(got, expected), f"inside window h_s={h_s}: {got} != {expected}"

    # At and above the cap g_b/k the response is clipped to zero.
    assert np.isclose(cap, 1.0), f"metre defaults must put the cap at 1 m, got {cap:g}"
    assert growth_response(cap, g_b, k, DT) == 0.0, "response must clip at h_s = g_b/k"
    assert growth_response(cap + 1.0, g_b, k, DT) == 0.0, "response must stay clipped above cap"

    # At and below the drowning threshold DT the response is zero.
    assert growth_response(DT, g_b, k, DT) == 0.0, "response must be 0 at h_s = DT"
    assert growth_response(DT - 1.0, g_b, k, DT) == 0.0, "response must be 0 below DT"

    # The response is monotonically decreasing across the window.
    xs = np.linspace(DT + 0.01, cap - 0.01, 200)
    ys = [growth_response(x, g_b, k, DT) for x in xs]
    assert all(ys[i] >= ys[i + 1] for i in range(len(ys) - 1)), "response must be non-increasing"
    assert all(y > 0.0 for y in ys), "response must be strictly positive strictly inside the window"

    # Alternative responses: shape checks only, they are not on the default path.
    # NOTE the cutoff is strict (`-a < x`), so x == -a is *outside* the support
    # and returns 0 -- not 1, which is what the normalisation would suggest.
    assert exp_drowning_response(-10.0, 5.0, 0.1) == 0.0, "exp response is 0 below -a"
    assert exp_drowning_response(-5.0, 5.0, 0.1) == 0.0, "exp response cutoff at -a is exclusive"
    assert np.isclose(exp_drowning_response(-4.999, 5.0, 0.1), np.exp(-0.1 * -4.999) / np.exp(0.5)), \
        "exp response is normalised to 1 just inside -a"
    assert exp_drowning_response(0.0, 5.0, 0.1) < exp_drowning_response(-1.0, 5.0, 0.1), \
        "exp response must decay with depth"

    f = linearresponse(-1.0, 10.0, 0.0)
    assert f(-1.0) == 0.0 and np.isclose(f(5.0), 5.0), "linearresponse clipping"

    print(f"response: OK  (window {DT} m < h_s < {cap:g} m, {len(xs)} interior samples)")


if __name__ == "__main__":
    main()
