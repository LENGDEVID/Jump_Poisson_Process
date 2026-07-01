"""
severity_fit.py - Task T3 (reworked: spliced body + tail severity).

Two jobs:

  1. DIAGNOSIS. Fit four single candidate severities (Exponential, Gamma,
     Lognormal, Pareto) by MLE and compare them by AIC/BIC + QQ-plots. This is
     the report's "which one distribution fits best?" evidence - and it shows the
     trap: the AIC winner (lognormal) fits the BODY but badly understates the
     TAIL. Two things make a single fit untrustworthy here:
       - a large discrete settlement mass (~18% of claims are exactly EUR 1,204,
         ~40% sit on a handful of values) biases the body likelihood;
       - the real tail is a heavy power law (Hill index alpha ~ 1.1), so the
         lognormal tail is hundreds of times too thin and its E[X^2] is ~75x
         below the empirical second moment from T2.

  2. CALIBRATION of the headline model: a SPLICED severity (lognormal body below
     a threshold u, Generalized-Pareto tail above u, fit peaks-over-threshold).
     The spliced contract is written to exports/severity_fit.json and consumed
     downstream via src.severity.SplicedSeverity.from_config().

Run:  python -m src.severity_fit

ACCEPTANCE: four fits compared (AIC + QQ), tail diagnosed (Hill alpha, mean-excess,
empirical-vs-fitted survival), tail_understated flagged, spliced model calibrated
and validated to track the empirical tail, all recorded into config.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st

from src import config, data_prep
from src.severity import SplicedSeverity

# scipy.stats frozen-distribution names, in display order (single-fit diagnosis).
CANDIDATES: tuple[str, ...] = ("expon", "gamma", "lognorm", "pareto")
PRETTY = {"expon": "Exponential", "gamma": "Gamma",
          "lognorm": "Lognormal", "pareto": "Pareto"}

# Splice design defaults.
SPLICE_QUANTILE: float = 0.90     # threshold u = 90th percentile of ClaimAmount
HILL_K: int = 500                 # order statistics for the Hill tail-index estimate
TAIL_UNDERSTATE_FACTOR: float = 2.0   # flag if empirical E[X^2] > factor * model E[X^2]


@dataclass
class Fit:
    name: str
    params: tuple
    k: int
    loglik: float
    aic: float
    bic: float
    model_E_X: float
    model_E_X2: float


# --------------------------------------------------------------------------- #
# Single-distribution fitting (diagnosis)                                       #
# --------------------------------------------------------------------------- #
def _fit_one(name: str, x: np.ndarray) -> Fit:
    """MLE-fit one distribution with loc fixed at 0 (severities are positive)."""
    dist = getattr(st, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "expon":
            params = dist.fit(x, floc=0)
            k = 1
        elif name == "pareto":
            xm = float(x.min())
            params = dist.fit(x, floc=0, fscale=xm)
            k = 1
        else:  # gamma, lognorm
            params = dist.fit(x, floc=0)
            k = 2
        loglik = float(dist.logpdf(x, *params).sum())
        try:
            m1 = float(dist.mean(*params))
        except Exception:
            m1 = float("nan")
        try:
            m2 = float(dist.moment(2, *params))
        except Exception:
            m2 = float("inf")
    n = x.size
    aic = 2 * k - 2 * loglik
    bic = k * np.log(n) - 2 * loglik
    return Fit(name, params, k, loglik, aic, bic, m1, m2)


def fit_all(x: np.ndarray) -> dict[str, Fit]:
    return {name: _fit_one(name, x) for name in CANDIDATES}


# --------------------------------------------------------------------------- #
# Discrete settlement-mass report (pitfall: the EUR 1,204 default settlements)  #
# --------------------------------------------------------------------------- #
def settlement_mass(x: np.ndarray, top: int = 5) -> dict:
    """Report the most-repeated claim values and their cumulative share. A large
    discrete mass means continuous-MLE/AIC ranking is body/mass-biased."""
    vals, counts = np.unique(np.round(x, 2), return_counts=True)
    order = np.argsort(-counts)[:top]
    rows = [(float(vals[i]), int(counts[i]), counts[i] / x.size) for i in order]
    cum_share = float(sum(r[2] for r in rows))
    print(f"\n  --- Discrete settlement mass (pitfall check) ---")
    for v, c, s in rows:
        print(f"    EUR {v:>10,.2f} : {c:>6,} claims  ({s:.2%})")
    print(f"    top-{top} cumulative share = {cum_share:.2%} of all claims "
          f"(continuous fits / AIC are biased by this mass)")
    return {"top_values": [{"value": v, "count": c, "share": s} for v, c, s in rows],
            "top_cumulative_share": cum_share}


# --------------------------------------------------------------------------- #
# Tail diagnostics                                                              #
# --------------------------------------------------------------------------- #
def hill_alpha(x: np.ndarray, k: int = HILL_K) -> float:
    """Hill estimator of the Pareto tail index alpha on the top-k order stats.
    alpha < 2 => infinite variance; alpha < 1 => infinite mean."""
    xs = np.sort(x)
    top = xs[-k:]
    hill = np.mean(np.log(top)) - np.log(xs[-k - 1])
    return float(1.0 / hill)


def survival_table(x: np.ndarray, lognorm_fit: Fit, spliced: SplicedSeverity,
                   levels=(0.99, 0.999, 0.9999)) -> dict:
    """Empirical vs single-lognormal vs spliced survival at high quantiles. The
    single lognormal collapses too fast; the spliced model should track empirical."""
    ln = st.lognorm
    print(f"\n  --- Tail survival: empirical vs single-lognormal vs spliced ---")
    print(f"    {'quantile':>10}{'x (EUR)':>14}{'emp P(X>x)':>13}"
          f"{'lognorm':>12}{'spliced':>12}{'logn ratio':>12}{'splice ratio':>13}")
    out = {}
    for q in levels:
        xv = float(np.quantile(x, q))
        emp = float((x > xv).mean())
        logn = float(ln.sf(xv, *lognorm_fit.params))
        spl = float(spliced.sf(xv))
        lr = emp / logn if logn > 0 else float("inf")
        sr = emp / spl if spl > 0 else float("inf")
        print(f"    {q:>10.4f}{xv:>14,.0f}{emp:>13.2e}{logn:>12.2e}"
              f"{spl:>12.2e}{lr:>12.1f}{sr:>13.2f}")
        out[f"q{q}"] = {"x": xv, "empirical": emp, "lognorm": logn,
                        "spliced": spl, "lognorm_ratio": lr, "spliced_ratio": sr}
    return out


# --------------------------------------------------------------------------- #
# Spliced fit (peaks-over-threshold)                                            #
# --------------------------------------------------------------------------- #
def fit_spliced(x: np.ndarray, q: float = SPLICE_QUANTILE) -> SplicedSeverity:
    """Body = lognormal fit on x <= u; tail = GPD fit on exceedances (x-u); the
    threshold u is the q-quantile (default 90th pct, above the settlement spikes)."""
    u = float(np.quantile(x, q))
    p = float((x > u).mean())
    body = x[x <= u]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        body_params = st.lognorm.fit(body, floc=0)             # (s, 0, scale)
        exc = x[x > u] - u
        xi, _, beta = st.genpareto.fit(exc, floc=0)            # (xi, 0, beta)
    return SplicedSeverity(
        u=u, p=p,
        body_name="lognorm", body_params=tuple(float(v) for v in body_params),
        tail_name="genpareto", tail_params=(float(xi), 0.0, float(beta)),
    )


# --------------------------------------------------------------------------- #
# Reporting / figures                                                          #
# --------------------------------------------------------------------------- #
def print_table(fits: dict[str, Fit], body_winner: str) -> None:
    print("\n  --- Single-fit comparison (n = {:,} claims) ---".format(
        config.N_CLAIMS if config.N_CLAIMS else 0))
    print(f"  {'model':<12}{'k':>3}{'logLik':>16}{'AIC':>16}{'BIC':>16}"
          f"{'model E[X]':>14}{'model E[X^2]':>16}")
    for name in CANDIDATES:
        f = fits[name]
        star = "  <-- best AIC (body)" if name == body_winner else ""
        ex = f"{f.model_E_X:,.0f}" if np.isfinite(f.model_E_X) else "inf/undef"
        ex2 = f"{f.model_E_X2:.3e}" if np.isfinite(f.model_E_X2) else "inf/undef"
        print(f"  {PRETTY[name]:<12}{f.k:>3}{f.loglik:>16,.1f}{f.aic:>16,.1f}"
              f"{f.bic:>16,.1f}{ex:>14}{ex2:>16}{star}")


def save_qq_plots(fits: dict[str, Fit], x: np.ndarray) -> None:
    """2x2 log-log QQ-plots; a good fit hugs the 45-degree line."""
    xs = np.sort(x)
    n = xs.size
    probs = (np.arange(1, n + 1) - 0.5) / n
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, name in zip(axes.ravel(), CANDIDATES):
        dist = getattr(st, name)
        theo = dist.ppf(probs, *fits[name].params)
        ax.loglog(theo, xs, ".", ms=2, color="#3b6ea5", alpha=0.5)
        lo = max(min(theo[theo > 0].min(), xs.min()), 1e-1)
        hi = max(theo.max(), xs.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_title(f"{PRETTY[name]}  (AIC={fits[name].aic:,.0f})")
        ax.set_xlabel("Model quantile (EUR)")
        ax.set_ylabel("Empirical quantile (EUR)")
    fig.suptitle("Severity QQ-plots (log-log) - French Motor ClaimAmount", fontsize=13)
    fig.tight_layout()
    out = config.FIGURES_DIR / "severity_qq.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved {out.relative_to(config.ROOT_DIR)}")


def save_tail_plot(fits: dict[str, Fit], spliced: SplicedSeverity, x: np.ndarray) -> None:
    """Log-survival: empirical vs single fits vs the spliced model. The single
    light fits fall away too fast; the spliced model tracks the empirical tail."""
    xs = np.sort(x)
    n = xs.size
    emp_surv = 1.0 - (np.arange(1, n + 1) - 0.5) / n
    grid = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 400)

    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.loglog(xs, emp_surv, ".", ms=2, color="black", alpha=0.4, label="Empirical")
    colors = {"expon": "#1D9E75", "gamma": "#8a6d3b",
              "lognorm": "#534AB7", "pareto": "#D85A30"}
    for name in CANDIDATES:
        sf = getattr(st, name).sf(grid, *fits[name].params)
        ax.loglog(grid, sf, lw=1.4, ls="--", color=colors[name], alpha=0.8,
                  label=f"{PRETTY[name]} (single)")
    ax.loglog(grid, spliced.sf(grid), lw=2.6, color="#c81d4e",
              label="Spliced lognorm+GPD")
    ax.axvline(spliced.u, color="gray", ls=":", lw=1)
    ax.text(spliced.u, 1.0, "  u", color="gray", va="top")
    ax.set_xlabel("Claim size  x  (EUR)")
    ax.set_ylabel("Survival  P(X > x)  (log)")
    ax.set_title("Severity tail: empirical vs single fits vs spliced model")
    ax.set_ylim(0.5 / n, 1.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = config.FIGURES_DIR / "severity_tail.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved {out.relative_to(config.ROOT_DIR)}")


def save_meanexcess_plot(x: np.ndarray, u: float) -> None:
    """Mean-excess e(v)=E[X-v | X>v] and Hill-alpha plot: both justify the
    threshold. A roughly LINEAR mean-excess above u supports a GPD tail; a stable
    Hill plateau supports the chosen tail index."""
    xs = np.sort(x)
    n = xs.size
    grid = np.quantile(x, np.linspace(0.5, 0.999, 80))
    me = [float((x[x > v] - v).mean()) for v in grid]

    ks = np.arange(20, min(3000, n - 1))
    alphas = [1.0 / (np.mean(np.log(xs[-k:])) - np.log(xs[-k - 1])) for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(grid, me, color="#3b6ea5")
    axes[0].axvline(u, color="crimson", ls="--", lw=1, label=f"u = {u:,.0f}")
    axes[0].set_title("Mean-excess function e(v) (linear-above-u => GPD tail)")
    axes[0].set_xlabel("threshold v (EUR)")
    axes[0].set_ylabel("mean excess e(v)")
    axes[0].legend()

    axes[1].plot(ks, alphas, color="#b5651d")
    axes[1].axhline(2.0, color="gray", ls=":", lw=1, label="alpha=2 (var threshold)")
    axes[1].set_title("Hill plot: tail index alpha vs k order statistics")
    axes[1].set_xlabel("k (largest order statistics)")
    axes[1].set_ylabel("Hill alpha estimate")
    axes[1].legend()

    fig.suptitle("Threshold diagnostics for the spliced tail", fontsize=13)
    fig.tight_layout()
    out = config.FIGURES_DIR / "severity_meanexcess.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved {out.relative_to(config.ROOT_DIR)}")


# --------------------------------------------------------------------------- #
# Orchestration                                                                 #
# --------------------------------------------------------------------------- #
def run() -> dict:
    print("== T3 severity_fit: single-fit diagnosis + spliced calibration ==")
    config.require_calibration()

    _, sev = data_prep.load_data()
    sev = data_prep.clean_severity(sev)
    x = sev["ClaimAmount"].to_numpy(dtype=float)
    print(f"  [data] fitting on {x.size:,} positive claim amounts "
          f"(min {x.min():,.2f}, median {np.median(x):,.2f}, max {x.max():,.0f})")

    # 1. Discrete settlement mass (pitfall report).
    mass = settlement_mass(x)

    # 2. Single-fit diagnosis (AIC body comparison).
    fits = fit_all(x)
    body_winner = min(CANDIDATES, key=lambda nm: fits[nm].aic)
    print_table(fits, body_winner)

    # 3. Tail heaviness + the tail_understated flag.
    alpha_hill = hill_alpha(x)
    emp_E_X2 = float(config.E_X2)
    ln_E_X2 = fits["lognorm"].model_E_X2
    ratio = emp_E_X2 / ln_E_X2 if np.isfinite(ln_E_X2) and ln_E_X2 > 0 else float("inf")
    tail_understated = ratio > TAIL_UNDERSTATE_FACTOR
    print(f"\n  --- Tail heaviness ---")
    print(f"    Hill tail index alpha ~ {alpha_hill:.2f}  "
          f"(alpha<2 => infinite variance; alpha<1 => infinite mean)")
    print(f"    empirical E[X^2] = {emp_E_X2:.3e} (T2)  vs  lognorm model "
          f"E[X^2] = {ln_E_X2:.3e}  -> {ratio:.1f}x")
    if tail_understated:
        print(f"    !! WARNING: best-AIC lognormal UNDERSTATES the tail "
              f"({ratio:.0f}x in E[X^2]). A single light fit is NOT safe for "
              f"VaR/TVaR/capital -> using a spliced GPD tail below.")

    # 4. Calibrate the spliced model and validate it tracks the empirical tail.
    spliced = fit_spliced(x, SPLICE_QUANTILE)
    print(f"\n  --- Spliced severity (lognormal body + GPD tail) ---")
    print(f"    {spliced.summary()}")
    surv = survival_table(x, fits["lognorm"], spliced)
    spliced_ok = surv["q0.999"]["spliced_ratio"] < 5.0   # within ~5x at the 99.9th pct
    print(f"    spliced tail tracks empirical at 99.9th pct? "
          f"{'YES' if spliced_ok else 'NO'} "
          f"(ratio {surv['q0.999']['spliced_ratio']:.2f} vs lognormal "
          f"{surv['q0.999']['lognorm_ratio']:.0f})")

    # 5. Figures.
    save_qq_plots(fits, x)
    save_tail_plot(fits, spliced, x)
    save_meanexcess_plot(x, spliced.u)

    # 6. Persist the artefact (diagnosis + spliced contract) for config to read.
    artefact = {
        "severity_model": "spliced_lognorm_gpd",
        "body_aic_winner": body_winner,
        "settlement_mass": mass,
        "hill_alpha": alpha_hill,
        "empirical_E_X2": emp_E_X2,
        "lognorm_model_E_X2": ln_E_X2,
        "model_vs_empirical_E_X2_ratio": ratio,
        "tail_understated": bool(tail_understated),
        "comparison": {
            name: {"k": fits[name].k, "loglik": fits[name].loglik,
                   "aic": fits[name].aic, "bic": fits[name].bic,
                   "model_E_X2": (fits[name].model_E_X2
                                  if np.isfinite(fits[name].model_E_X2) else None)}
            for name in CANDIDATES
        },
        "tail_survival_check": surv,
        "splice": {
            "threshold_u": spliced.u,
            "tail_quantile": SPLICE_QUANTILE,
            "p_exceed": spliced.p,
            "body_name": spliced.body_name,
            "body_params": list(spliced.body_params),
            "tail_name": spliced.tail_name,
            "tail_params": list(spliced.tail_params),
            "xi": spliced.xi,
            "alpha": 1.0 / spliced.xi,
            "variance_is_finite": spliced.variance_is_finite,
            "spliced_mean": spliced.mean(),
        },
    }
    with open(config.SEVERITY_FIT_JSON, "w") as fh:
        json.dump(artefact, fh, indent=2)
    print(f"\n  [write] {config.SEVERITY_FIT_JSON.relative_to(config.ROOT_DIR)} "
          f"(config severity contract = spliced lognorm+GPD)")
    return artefact


if __name__ == "__main__":
    run()
