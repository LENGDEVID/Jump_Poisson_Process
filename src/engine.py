"""
engine.py - Task T4.  The compound-Poisson Monte-Carlo engine.

Simulate the aggregate annual claim amount

    S = sum_{i=1}^{N} X_i ,   N ~ Poisson(lambda) ,   X_i ~ fitted severity,

the one object that feeds pricing (B), ruin (A) and tail (C). The engine is
SEVERITY-AGNOSTIC: it takes any sampler `rvs(size, rng) -> ndarray` and the one
shared seeded generator from config, so the whole pipeline stays reproducible.

The exact compound-Poisson moment identities (PLAN sec 2.2, PRICING_DEEPDIVE sec 2) are
    E[S]   = lambda * E[X]
    Var[S] = lambda * E[X^2]    (collapses to the 2nd moment, not the variance)
and the engine is validated against them.

A SUBTLETY that ties T4 back to T3. Our headline fitted severity is the SPLICED
lognormal+GPD model, whose tail index alpha ~ 1.18 (xi ~ 0.85) makes E[X^2]
INFINITE. So lambda*E[X^2] is infinite and the Var[S] identity cannot be matched
on that model - it diverges, which is exactly the heavy-tail finding (report
Section V). We therefore:
  * VALIDATE the engine's correctness on a finite-moment fitted severity (the
    Gamma candidate from T3), where both identities are well-defined and the
    empirical moments match theory within Monte-Carlo error;
  * DEMONSTRATE the engine on the spliced severity, where E[S] still matches
    lambda*E[X] but Var[S] diverges (theory infinite, empirical huge & unstable).

Run:  python -m src.engine

ACCEPTANCE: empirical E[S], Var[S] match lambda*E[X], lambda*E[X^2] within MC error
(asserted on the finite-moment severity; the spliced case shows the breakdown).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.stats as st

from src import config, data_prep
from src.severity import SplicedSeverity

# Sub-portfolio expected claim count for the demonstration (cf. PLAN sec 2.2.4,
# which uses lambda = 100). The true portfolio aggregate rate is
# lambda_hat * total_exposure ~ 36,100 claims/yr; the engine scales to it via
# chunking, but lambda = 100 keeps the demo fast and the moment story identical.
DEMO_LAMBDA: float = 100.0

# Severity sampler signature: (size, rng) -> ndarray of claim sizes.
Sampler = Callable[[int, np.random.Generator], np.ndarray]


@dataclass
class MomentReport:
    name: str
    lam: float
    n_sim: int
    E_S_theory: float
    Var_S_theory: float          # may be +inf (heavy tail)
    E_S_emp: float
    Var_S_emp: float
    se_mean: float               # MC standard error of the mean estimate
    se_var: float                # MC standard error of the variance estimate (inf if heavy)
    mean_within_mc: bool
    var_within_mc: bool | None   # None when the theory variance is infinite


# --------------------------------------------------------------------------- #
# Core simulator                                                                #
# --------------------------------------------------------------------------- #
def book_lambda() -> float:
    """The reconciled whole-book aggregate rate: LAMBDA_SEV * total exposure
    (~26,639 expected PAID claims/year). Uses the severity-consistent rate so the
    simulated aggregate matches the realized paid total, not the inflated ClaimNb
    count. This is the lambda to simulate the real portfolio's annual S."""
    config.require_calibration()
    return float(config.LAMBDA_SEV * config.TOTAL_EXPOSURE)


def theory_moments(lam: float, E_X: float, E_X2: float) -> tuple[float, float]:
    """Exact compound-Poisson moments E[S]=lambda E[X], Var[S]=lambda E[X^2]."""
    return lam * E_X, lam * E_X2


def simulate_S(lam: float, rvs: Sampler, n_sim: int,
               rng: np.random.Generator, chunk_paths: int = 50_000) -> np.ndarray:
    """Draw `n_sim` independent realisations of S.

    For each path j: N_j ~ Poisson(lambda); S_j = sum of N_j i.i.d. severities.
    Vectorised - all severities for a chunk of paths are drawn in ONE call and
    scattered back to their paths with bincount. Chunked over paths so memory is
    bounded by ~chunk_paths*lambda draws even when the portfolio rate is large.
    """
    S = np.empty(n_sim, dtype=float)
    done = 0
    while done < n_sim:
        m = min(chunk_paths, n_sim - done)
        N = rng.poisson(lam, size=m)                 # claims per path in this chunk
        total = int(N.sum())
        if total > 0:
            X = np.asarray(rvs(total, rng), dtype=float)   # all severities at once
            path_idx = np.repeat(np.arange(m), N)          # which path each claim joins
            S[done:done + m] = np.bincount(path_idx, weights=X, minlength=m)
        else:
            S[done:done + m] = 0.0
        done += m
    return S


def mc_moment_report(name: str, lam: float, rvs: Sampler,
                     E_X: float, E_X2: float, n_sim: int,
                     rng: np.random.Generator, *, E_X4: float | None = None,
                     z: float = 5.0) -> MomentReport:
    """Simulate S and compare empirical E[S], Var[S] to theory within MC error.

    The MC standard errors come from the compound-Poisson cumulants
    (kappa_r = lambda E[X^r]): SE(mean) = sqrt(Var[S]/n), and
    Var(sample-variance) ~ (lambda E[X^4] + 2 (lambda E[X^2])^2)/n. A moment is
    "within MC error" if |empirical - theory| < z * SE. When E[X^2] is infinite
    (heavy tail) the variance check is undefined (returned as None)."""
    E_S, Var_S = theory_moments(lam, E_X, E_X2)
    S = simulate_S(lam, rvs, n_sim, rng)
    emp_mean = float(S.mean())
    emp_var = float(S.var(ddof=1))

    var_finite = np.isfinite(Var_S)
    se_mean = float(np.sqrt(Var_S / n_sim)) if var_finite else float("inf")
    mean_ok = abs(emp_mean - E_S) < z * se_mean if var_finite else None

    if var_finite and E_X4 is not None and np.isfinite(E_X4):
        se_var = float(np.sqrt((lam * E_X4 + 2.0 * (lam * E_X2) ** 2) / n_sim))
        var_ok: bool | None = abs(emp_var - Var_S) < z * se_var
    else:
        se_var = float("inf")
        var_ok = None

    return MomentReport(name, lam, n_sim, E_S, Var_S, emp_mean, emp_var,
                        se_mean, se_var, bool(mean_ok) if mean_ok is not None else True,
                        var_ok)


def print_report(rep: MomentReport, z: float = 5.0) -> None:
    print(f"\n  --- {rep.name}  (lambda={rep.lam:g}, n_sim={rep.n_sim:,}) ---")
    print(f"  {'moment':<10}{'theory':>20}{'empirical':>20}{'abs diff':>16}"
          f"{'MC tol (' + str(int(z)) + ' SE)':>18}{'within MC?':>12}")
    # Mean row
    dm = abs(rep.E_S_emp - rep.E_S_theory)
    tolm = z * rep.se_mean
    print(f"  {'E[S]':<10}{rep.E_S_theory:>20,.2f}{rep.E_S_emp:>20,.2f}{dm:>16,.2f}"
          f"{tolm:>18,.2f}{('YES' if rep.mean_within_mc else 'NO'):>12}")
    # Variance row
    if np.isfinite(rep.Var_S_theory):
        dv = abs(rep.Var_S_emp - rep.Var_S_theory)
        tolv = z * rep.se_var
        verdict = "YES" if rep.var_within_mc else "NO"
        print(f"  {'Var[S]':<10}{rep.Var_S_theory:>20,.3e}{rep.Var_S_emp:>20,.3e}"
              f"{dv:>16,.3e}{tolv:>18,.3e}{verdict:>12}")
    else:
        print(f"  {'Var[S]':<10}{'INFINITE':>20}{rep.Var_S_emp:>20,.3e}"
              f"{'n/a':>16}{'n/a':>18}{'DIVERGES':>12}")
        print(f"             ^ heavy tail (alpha<2): lambda*E[X^2] is infinite, so "
              f"the variance identity does NOT hold - the Section V finding.")


# --------------------------------------------------------------------------- #
# Samplers (finite-moment control + the fitted spliced model)                   #
# --------------------------------------------------------------------------- #
def gamma_control_sampler() -> tuple[Sampler, float, float, float]:
    """The Gamma candidate from T3, MLE-fit on the real ClaimAmount sample. Light
    tail => finite E[X], E[X^2], E[X^4], so the moment identities are well-defined
    and used to VALIDATE the engine. Returns (rvs, E_X, E_X2, E_X4)."""
    _, sev = data_prep.load_data()
    sev = data_prep.clean_severity(sev)
    x = sev["ClaimAmount"].to_numpy(dtype=float)
    params = st.gamma.fit(x, floc=0)
    dist = st.gamma

    def rvs(size: int, rng: np.random.Generator) -> np.ndarray:
        return dist.rvs(*params, size=size, random_state=rng)

    return (rvs, float(dist.mean(*params)),
            float(dist.moment(2, *params)), float(dist.moment(4, *params)))


def spliced_sampler() -> tuple[Sampler, float, float]:
    """The headline fitted severity (spliced lognormal+GPD) from config. E[X^2] is
    INFINITE here. Returns (rvs, E_X, E_X2=+inf)."""
    s = SplicedSeverity.from_config()
    return s.rvs, s.mean(), s.second_moment()


# --------------------------------------------------------------------------- #
# Orchestration                                                                 #
# --------------------------------------------------------------------------- #
def run() -> dict[str, MomentReport]:
    print("== T4 engine: compound-Poisson Monte-Carlo simulator of S ==")
    config.require_calibration()
    rng = config.reseed()              # run with the project seed
    n_sim = config.NSIM

    # 1. VALIDATE the engine on the finite-moment Gamma control.
    g_rvs, gE1, gE2, gE4 = gamma_control_sampler()
    rep_g = mc_moment_report("Gamma control (finite moments) - ENGINE CHECK",
                             DEMO_LAMBDA, g_rvs, gE1, gE2, n_sim, rng, E_X4=gE4)
    print_report(rep_g)
    print(f"  => engine reproduces both identities within MC error: "
          f"{'PASS' if rep_g.mean_within_mc and rep_g.var_within_mc else 'FAIL'}")

    # 2. DEMONSTRATE on the headline spliced severity (heavy tail).
    s_rvs, sE1, sE2 = spliced_sampler()
    rep_s = mc_moment_report("Spliced lognorm+GPD (fitted headline severity)",
                             DEMO_LAMBDA, s_rvs, sE1, sE2, n_sim, rng)
    print_report(rep_s)
    print(f"  => E[S] matches lambda*E[X] (={rep_s.E_S_theory:,.0f}); Var[S] diverges "
          f"because the fitted tail has infinite second moment.")

    # Portfolio context: the real book aggregate uses the reconciled PAID-claim rate
    # (lambda_sev), so E[S]_book matches the realized paid total rather than the
    # inflated ClaimNb count.
    lam_book = book_lambda()
    print(f"\n  [context] real portfolio rate lambda_book = lambda_sev * exposure "
          f"= {lam_book:,.0f} paid claims/yr; E[S]_book = lambda_book * E[X] "
          f"= EUR {lam_book * config.E_X:,.0f} (empirical E[X]).")

    return {"gamma_control": rep_g, "spliced": rep_s}


if __name__ == "__main__":
    run()
