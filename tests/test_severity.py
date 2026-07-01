"""
Unit test for src/severity.py - the spliced SplicedSeverity object.

Acceptance criterion: the spliced severity built from config is internally
consistent (sf = 1 - cdf, sf(ppf(q)) = 1 - q), its moments correctly reflect the
heavy tail (mean finite, variance INFINITE because xi >= 1/2), and sampling is
reproducible through the project's one shared seeded generator.

Run:  python -m tests.test_severity      (or: python -m pytest tests/)
"""

from __future__ import annotations

import numpy as np

from src import config
from src.severity import SplicedSeverity


def test_spliced_severity_object() -> None:
    s = SplicedSeverity.from_config()

    # 1. Distribution-function self-consistency across body and tail regimes.
    q = np.array([0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999])
    assert np.allclose(s.sf(s.ppf(q)), 1.0 - q, atol=1e-6), "sf(ppf(q)) must equal 1-q"

    x = np.array([10.0, 500.0, s.u * 0.5, s.u, s.u * 2, 50_000.0, 1e6])
    assert np.allclose(s.cdf(x) + s.sf(x), 1.0, atol=1e-9), "cdf + sf must equal 1"
    assert np.all(s.pdf(x) >= 0.0)

    # 2. Continuity / monotonicity sanity: SF is decreasing and equals p at u.
    assert abs(float(s.sf(s.u)) - s.p) < 1e-9
    xs = np.sort(x)
    assert np.all(np.diff(s.sf(xs)) <= 1e-12)

    # 3. Moments reflect the heavy tail: mean finite, variance/E[X^2] infinite.
    assert np.isfinite(s.mean()) and s.mean() > 0
    assert s.xi >= 0.5 and not s.variance_is_finite
    assert s.var() == float("inf")
    assert s.second_moment() == float("inf")

    # 4. Reproducibility through the ONE shared seeded generator.
    config.reseed()
    a = s.rvs(10_000, config.rng)
    config.reseed()
    b = s.rvs(10_000, config.rng)
    assert np.array_equal(a, b), "draws must be identical after reseed"
    assert np.all(a > 0)

    print(f"PASS test_spliced_severity_object: {s.summary()}")


if __name__ == "__main__":
    test_spliced_severity_object()
