"""
Unit test for T4 (engine.py) - the compound-Poisson Monte-Carlo simulator.

Acceptance criterion: empirical E[S] and Var[S] match lambda*E[X] and
lambda*E[X^2] within Monte-Carlo error. This is asserted on a FINITE-moment
fitted severity (the Gamma candidate), where both identities are well-defined.
The headline spliced severity has infinite E[X^2], so the test also checks that
the engine correctly represents the variance BREAKDOWN (theory infinite) while
the mean identity still holds.

Run:  python -m tests.test_engine      (or: python -m pytest tests/)
"""

from __future__ import annotations

import numpy as np

from src import engine


def test_engine_moment_identities() -> None:
    reps = engine.run()                      # runs on the project seed
    g = reps["gamma_control"]
    s = reps["spliced"]

    # 1. Finite-moment severity: BOTH identities hold within Monte-Carlo error.
    assert g.mean_within_mc, "E[S] outside MC error on the finite-moment control"
    assert g.var_within_mc, "Var[S] outside MC error on the finite-moment control"
    assert abs(g.E_S_emp / g.E_S_theory - 1.0) < 0.01
    assert abs(g.Var_S_emp / g.Var_S_theory - 1.0) < 0.05

    # 2. Heavy-tailed spliced severity: the variance identity DIVERGES (theory
    #    infinite), and the engine flags it rather than reporting a false match.
    assert not np.isfinite(s.Var_S_theory)
    assert s.var_within_mc is None
    assert np.isfinite(s.Var_S_emp) and s.Var_S_emp > 0.0   # empirical is finite-but-unstable

    # 3. The mean identity E[S]=lambda*E[X] is finite and still holds (order of
    #    magnitude) even for the heavy tail.
    assert np.isfinite(s.E_S_theory) and s.E_S_theory > 0.0
    assert abs(s.E_S_emp / s.E_S_theory - 1.0) < 0.25

    print(f"PASS test_engine_moment_identities: "
          f"Gamma E[S] {g.E_S_emp:,.0f} vs {g.E_S_theory:,.0f}, "
          f"Var[S] {g.Var_S_emp:.3e} vs {g.Var_S_theory:.3e}; "
          f"spliced Var diverges (theory inf, emp {s.Var_S_emp:.2e}).")


if __name__ == "__main__":
    test_engine_moment_identities()
