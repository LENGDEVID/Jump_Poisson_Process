"""
Unit test for T3 (severity_fit.py), reworked for the spliced severity.

Acceptance criterion: the four single candidates are fitted and compared by AIC;
the tail is DIAGNOSED (Hill alpha + empirical-vs-fitted survival) and the
`tail_understated` pitfall is flagged; and the headline SPLICED model is
calibrated, validated to track the empirical tail, and recorded into config.

Run:  python -m tests.test_severity_fit      (or: python -m pytest tests/)
"""

from __future__ import annotations

import importlib

from src import config, severity_fit


def test_spliced_severity_acceptance() -> None:
    art = severity_fit.run()

    # 1. The single-fit AIC comparison still covers all four candidates.
    comp = art["comparison"]
    assert set(comp) == set(severity_fit.CANDIDATES)
    for name in severity_fit.CANDIDATES:
        assert comp[name]["aic"] == comp[name]["aic"]  # not NaN

    # 2. The body (AIC) winner is the lowest-AIC candidate.
    assert art["body_aic_winner"] == min(
        severity_fit.CANDIDATES, key=lambda nm: comp[nm]["aic"]
    )

    # 3. Tail diagnosed and the understatement pitfall flagged. The single best-AIC
    #    fit must NOT be trusted for the tail: empirical E[X^2] >> model E[X^2].
    assert art["hill_alpha"] < 2.0, "tail should be heavy (alpha < 2)"
    assert art["tail_understated"] is True
    assert art["model_vs_empirical_E_X2_ratio"] > severity_fit.TAIL_UNDERSTATE_FACTOR

    # 4. The spliced model is recorded and tracks the empirical tail far better
    #    than the single lognormal at the 99.9th percentile.
    splice = art["splice"]
    for key in ("threshold_u", "p_exceed", "body_name", "body_params",
                "tail_name", "tail_params", "xi"):
        assert key in splice
    s999 = art["tail_survival_check"]["q0.999"]
    assert s999["spliced_ratio"] < 5.0 < s999["lognorm_ratio"], (
        f"spliced should hug empirical (ratio {s999['spliced_ratio']:.2f}) while "
        f"lognormal misses badly (ratio {s999['lognorm_ratio']:.0f})"
    )

    # 5. config reloads the SPLICED contract (single source of truth for the pipeline).
    rl = importlib.reload(config)
    assert rl.SEVERITY_MODEL == "spliced_lognorm_gpd"
    assert rl.SEVERITY_THRESHOLD_U is not None and rl.SEVERITY_TAIL_PARAMS is not None
    assert rl.SEVERITY_TAIL_UNDERSTATED is True

    print(f"PASS test_spliced_severity_acceptance: body={art['body_aic_winner']}, "
          f"Hill alpha={art['hill_alpha']:.2f}, E[X^2] miss="
          f"{art['model_vs_empirical_E_X2_ratio']:.0f}x, "
          f"u={splice['threshold_u']:,.0f}, xi={splice['xi']:.3f}, "
          f"spliced 99.9 ratio={s999['spliced_ratio']:.2f}")


if __name__ == "__main__":
    test_spliced_severity_acceptance()
