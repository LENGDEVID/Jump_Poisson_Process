"""
config.py - Single source of truth for the compound Poisson motor project.

INVARIANTS enforced here:
  * This file is the ONLY place that defines lambda, the loading theta, the
    random seed, the chosen severity model, and every file path. Every other
    module imports from here.
  * All randomness in the project flows through ONE seeded generator: `rng`.
  * The calibrated quantities (lambda, severity moments) are NOT hard-coded
    placeholders. They are loaded from `exports/calibration.json`, which
    `data_prep.py` (task T2) writes from the real French Motor data. Before
    T2 has been run the calibrated fields are `None`, so any downstream module
    that forgets to calibrate fails loudly instead of silently using a fake
    number. No placeholder (lambda=100, E[X]=2000) can leak downstream.

Run `python -m src.data_prep` once to populate the calibration; after that every
module that does `from src import config` sees the real values.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# 1. Paths (all relative to the project root, which is this file's parent's     #
#    parent so the package can be imported from anywhere).                       #
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "Datasets"
FIGURES_DIR: Path = ROOT_DIR / "figures"
EXPORTS_DIR: Path = ROOT_DIR / "exports"

FREQ_CSV: Path = DATA_DIR / "freMTPL2freq.csv"
SEV_CSV: Path = DATA_DIR / "freMTPL2sev.csv"

# The calibration artefact written by data_prep.py (T2) and read back below.
CALIBRATION_JSON: Path = EXPORTS_DIR / "calibration.json"

# The severity-fit artefact written by severity_fit.py (T3): the four-way AIC
# comparison, the tail diagnostics, and the SPLICED severity contract (threshold,
# body, tail, exceedance prob). Read back below to set the severity model the
# whole pipeline consumes (via src.severity.SplicedSeverity.from_config()).
SEVERITY_FIT_JSON: Path = EXPORTS_DIR / "severity_fit.json"

# Make sure output dirs exist on import so no module has to mkdir.
FIGURES_DIR.mkdir(exist_ok=True)
EXPORTS_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------- #
# 2. Reproducibility: ONE seeded generator for the whole project.              #
# --------------------------------------------------------------------------- #
SEED: int = 42
rng: np.random.Generator = np.random.default_rng(SEED)


def reseed() -> np.random.Generator:
    """Reset the shared generator to its initial seed (used by unit tests so a
    test run is independent of whatever consumed `rng` before it)."""
    global rng
    rng = np.random.default_rng(SEED)
    return rng


# --------------------------------------------------------------------------- #
# 3. Modelling choices (loadings, simulation size, severity family).           #
#    These are genuine design parameters, not data-derived placeholders.       #
# --------------------------------------------------------------------------- #
THETA: float = 0.20          # expected-value-principle loading  c = (1+theta) E[S]
ALPHA: float = 1.0           # std-dev-principle loading         c = E[S] + alpha SD[S]
BETA: float = 1e-6           # variance-principle loading        c = E[S] + beta Var[S]

NSIM: int = 200_000          # Monte-Carlo paths for the aggregate-loss engine (T4+)

# Default severity family. The headline model is a SPLICED severity: a lognormal
# body below a threshold u and a Generalized-Pareto (GPD) tail above it. T3
# (severity_fit.py) calibrates the splice and records it in severity_fit.json,
# which is loaded below to populate the spliced contract.
SEVERITY_MODEL_DEFAULT: str = "spliced_lognorm_gpd"

# Tail / solvency conventions reused across modules.
VAR_LEVELS: tuple[float, ...] = (0.95, 0.99, 0.995)  # Solvency-II style levels


# --------------------------------------------------------------------------- #
# 4. Calibrated quantities, loaded from the T2 artefact (None until T2 runs).  #
# --------------------------------------------------------------------------- #
def _load_calibration() -> dict:
    """Read exports/calibration.json if data_prep has produced it, else {}."""
    if CALIBRATION_JSON.exists():
        with open(CALIBRATION_JSON, "r") as fh:
            return json.load(fh)
    return {}


_calib: dict = _load_calibration()

# Frequency side. TWO rates, answering different questions (see data_prep.py):
#   LAMBDA     = frequency rate from ClaimNb  -> how often claims are REPORTED.
#                Use for the frequency model / over-dispersion / GLM.
#   LAMBDA_SEV = severity-consistent rate from claims that carry a paid amount
#                -> how often claims are PAID. Use for the AGGREGATE loss S
#                (pricing, ruin, tail), so E[S]=lambda*E[X] matches the realized
#                paid total instead of over-stating it by the freq<->sev mismatch.
LAMBDA: float | None = _calib.get("lambda_hat")          # claims per policy-year (frequency)
LAMBDA_SEV: float | None = _calib.get("lambda_sev")      # claims per policy-year (paid/aggregate)
TOTAL_EXPOSURE: float | None = _calib.get("total_exposure")
N_POLICIES: int | None = _calib.get("n_policies")

# Severity side (moments of X, in euros)
E_X: float | None = _calib.get("E_X")                    # E[X]
E_X2: float | None = _calib.get("E_X2")                  # E[X^2]
SD_X: float | None = _calib.get("SD_X")                  # sqrt(Var(X))
N_CLAIMS: int | None = _calib.get("n_claims")

# Aggregate-loss moments from the compound-Poisson identities E[S]=lambda E[X],
# Var[S]=lambda E[X^2]. These use LAMBDA_SEV (the reconciled paid-claim rate), NOT
# the frequency rate, so the aggregate is not inflated by the freq<->sev mismatch.
E_S: float | None = (LAMBDA_SEV * E_X) if (LAMBDA_SEV is not None and E_X is not None) else None
VAR_S: float | None = (LAMBDA_SEV * E_X2) if (LAMBDA_SEV is not None and E_X2 is not None) else None
SD_S: float | None = float(np.sqrt(VAR_S)) if VAR_S is not None else None


# --------------------------------------------------------------------------- #
# 4b. Chosen severity model, loaded from the T3 artefact (default until T3).   #
# --------------------------------------------------------------------------- #
def _load_severity_fit() -> dict:
    if SEVERITY_FIT_JSON.exists():
        with open(SEVERITY_FIT_JSON, "r") as fh:
            return json.load(fh)
    return {}


_sevfit: dict = _load_severity_fit()
_splice: dict = _sevfit.get("splice", {})

# Effective severity family name for the whole pipeline.
SEVERITY_MODEL: str = _sevfit.get("severity_model", SEVERITY_MODEL_DEFAULT)

# --- The SPLICED severity contract (None until T3 has run). -----------------
# Downstream modules do NOT read these tuples directly; they call
# src.severity.SplicedSeverity.from_config(), which assembles them into a usable
# object. Kept here so config.py remains the single source of truth.
SEVERITY_THRESHOLD_U: float | None = _splice.get("threshold_u")     # splice point u
SEVERITY_P_EXCEED: float | None = _splice.get("p_exceed")           # P(X > u)
SEVERITY_BODY_NAME: str | None = _splice.get("body_name")           # "lognorm"
SEVERITY_BODY_PARAMS: tuple | None = (
    tuple(_splice["body_params"]) if _splice.get("body_params") is not None else None
)
SEVERITY_TAIL_NAME: str | None = _splice.get("tail_name")           # "genpareto"
SEVERITY_TAIL_PARAMS: tuple | None = (
    tuple(_splice["tail_params"]) if _splice.get("tail_params") is not None else None
)
# GPD shape (tail index alpha = 1/xi) and whether the fitted tail variance is finite.
SEVERITY_TAIL_XI: float | None = _splice.get("xi")
SEVERITY_VAR_FINITE: bool = bool(_splice.get("variance_is_finite", False))

# The headline finding T3 surfaces: the single best-AIC body fit understates the
# tail (its model E[X^2] is far below the empirical E_X2 from T2). Tail/solvency
# work uses the GPD tail above; variance loadings use the empirical E_X2.
SEVERITY_TAIL_UNDERSTATED: bool | None = _sevfit.get("tail_understated")


def require_calibration() -> None:
    """Downstream modules call this first. Raises a clear error if T2 has not
    been run, so a fake/placeholder number can never leak into pricing, ruin,
    or tail results."""
    if LAMBDA is None or LAMBDA_SEV is None or E_X is None:
        raise RuntimeError(
            "Model is not calibrated yet (or calibration.json predates the freq<->sev "
            "reconciliation and lacks lambda_sev). Run `python -m src.data_prep` (task T2) "
            "to (re)write exports/calibration.json before using downstream modules."
        )


def summary() -> str:
    """One-line human-readable state of the calibration (used in prints)."""
    if LAMBDA is None:
        return "config: UNCALIBRATED (run src.data_prep)"
    lam_sev = f"{LAMBDA_SEV:.5f}" if LAMBDA_SEV is not None else "None"
    return (
        f"config: lambda_freq={LAMBDA:.5f} | lambda_sev={lam_sev}/policy-yr | "
        f"E[X]={E_X:,.2f} | E[X^2]={E_X2:,.3e} | E[S]={E_S:,.2f} | SD[S]={SD_S:,.2f} | "
        f"severity={SEVERITY_MODEL} | seed={SEED}"
    )


if __name__ == "__main__":
    print(summary())
