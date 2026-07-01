"""
data_prep.py - Task T2.

Load the real French Motor v2 tables, VERIFY their columns, clean them, join
frequency <-> severity, and CALIBRATE the homogeneous compound-Poisson model:

    lambda_hat = sum(ClaimNb) / sum(Exposure)        (claims per policy-year)
    E[X], E[X^2], SD(X)                              (severity moments, euros)

The calibrated quantities are written to exports/calibration.json, which
config.py reads back. This is the step that replaces the illustrative
placeholders (lambda=100, E[X]=2000) with values from the real data.

Run:  python -m src.data_prep

Acceptance criterion (also asserted in tests/test_data_prep.py):
  * lambda_hat lands in a plausible motor-TPL range (0.05-0.15 claims/policy-yr);
  * the freq<->sev claim-count mismatch rate is computed and reported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

# Expected v2 schema -- we assert against these so a silently re-exported CSV
# (changed case / renamed column) fails fast instead of mis-calibrating.
FREQ_COLUMNS = {
    "IDpol", "ClaimNb", "Exposure", "Area", "VehPower", "VehAge",
    "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Density", "Region",
}
SEV_COLUMNS = {"IDpol", "ClaimAmount"}

# Plausibility window for a motor-TPL portfolio claim rate.
LAMBDA_LOW, LAMBDA_HIGH = 0.05, 0.15


@dataclass
class Calibration:
    """Everything T2 hands downstream. Serialised to calibration.json and read
    back by config.py."""
    lambda_hat: float
    lambda_sev: float
    total_exposure: float
    n_policies: int
    total_claims: int
    E_X: float
    E_X2: float
    SD_X: float
    n_claims: int
    mismatch_rate: float
    n_exposure_gt1: int
    severity_model: str
    seed: int


# --------------------------------------------------------------------------- #
# Load + verify                                                                 #
# --------------------------------------------------------------------------- #
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two raw CSVs and verify their columns against the v2 schema."""
    freq = pd.read_csv(config.FREQ_CSV)
    sev = pd.read_csv(config.SEV_CSV)

    missing_f = FREQ_COLUMNS - set(freq.columns)
    missing_s = SEV_COLUMNS - set(sev.columns)
    if missing_f:
        raise ValueError(f"freq table missing expected columns: {sorted(missing_f)}")
    if missing_s:
        raise ValueError(f"sev table missing expected columns: {sorted(missing_s)}")

    return freq, sev


# --------------------------------------------------------------------------- #
# Clean                                                                         #
# --------------------------------------------------------------------------- #
def clean_severity(sev: pd.DataFrame) -> pd.DataFrame:
    """Severities must be strictly positive. Drop non-positive / NaN amounts and
    report what was removed."""
    n0 = len(sev)
    sev = sev.dropna(subset=["ClaimAmount"])
    sev = sev[sev["ClaimAmount"] > 0].copy()
    removed = n0 - len(sev)
    print(f"  [clean] dropped {removed:,} non-positive/NaN ClaimAmount rows "
          f"({removed / n0:.3%} of severity table)")
    return sev


# --------------------------------------------------------------------------- #
# Calibrate                                                                     #
# --------------------------------------------------------------------------- #
def estimate_lambda(freq: pd.DataFrame) -> tuple[float, float, int]:
    """lambda_hat = sum(ClaimNb)/sum(Exposure); exposure is the correct
    denominator (a half-year policy has half the chance to claim)."""
    total_claims = int(freq["ClaimNb"].sum())
    total_exposure = float(freq["Exposure"].sum())
    lambda_hat = total_claims / total_exposure
    return lambda_hat, total_exposure, total_claims


def severity_moments(sev: pd.DataFrame) -> tuple[float, float, float, int]:
    """Empirical E[X], E[X^2], SD(X) from the cleaned ClaimAmount sample.
    These feed E[S]=lambda E[X] and Var[S]=lambda E[X^2] downstream."""
    x = sev["ClaimAmount"].to_numpy(dtype=float)
    E_X = float(x.mean())
    E_X2 = float((x ** 2).mean())
    SD_X = float(x.std(ddof=1))
    return E_X, E_X2, SD_X, int(x.size)


def count_mismatch(freq: pd.DataFrame, sev: pd.DataFrame) -> float:
    """Share of policies whose ClaimNb != number of severity rows. A known,
    documented data-quality issue in the French Motor data (Section 3.5)."""
    sev_rows = sev.groupby("IDpol").size().rename("sev_rows")
    check = (
        freq[["IDpol", "ClaimNb"]]
        .merge(sev_rows, left_on="IDpol", right_index=True, how="left")
        .fillna({"sev_rows": 0})
    )
    return float((check["ClaimNb"] != check["sev_rows"]).mean())


# --------------------------------------------------------------------------- #
# Diagnostic figure                                                             #
# --------------------------------------------------------------------------- #
def save_diagnostic_figure(freq: pd.DataFrame, sev: pd.DataFrame) -> None:
    """One figure: claim-count distribution, exposure histogram, and the
    severity distribution on a log scale (showing the heavy tail)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    counts = freq["ClaimNb"].value_counts().sort_index()
    axes[0].bar(counts.index.astype(str), counts.values, color="#3b6ea5")
    axes[0].set_yscale("log")
    axes[0].set_title("Claim count per policy (log y)")
    axes[0].set_xlabel("ClaimNb")
    axes[0].set_ylabel("Policies")

    axes[1].hist(freq["Exposure"], bins=60, color="#5a9367")
    axes[1].axvline(1.0, color="crimson", ls="--", lw=1, label="Exposure = 1")
    axes[1].set_title("Exposure (years in force)")
    axes[1].set_xlabel("Exposure")
    axes[1].legend()

    x = sev["ClaimAmount"].to_numpy()
    axes[2].hist(np.log10(x), bins=60, color="#b5651d")
    axes[2].set_title("Claim amount (log10 euros) - heavy tail")
    axes[2].set_xlabel("log10(ClaimAmount)")

    fig.suptitle("T2 data diagnostics - French Motor v2", fontsize=13)
    fig.tight_layout()
    out = config.FIGURES_DIR / "data_prep_diagnostics.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved {out.relative_to(config.ROOT_DIR)}")


# --------------------------------------------------------------------------- #
# Orchestration                                                                 #
# --------------------------------------------------------------------------- #
def run() -> Calibration:
    print("== T2 data_prep: load, verify, clean, calibrate ==")
    freq, sev = load_data()
    print(f"  [load] freq {freq.shape[0]:,} policies | sev {sev.shape[0]:,} claims")

    n_exposure_gt1 = int((freq["Exposure"] > 1).sum())
    print(f"  [verify] columns OK | {n_exposure_gt1:,} rows with Exposure>1 "
          f"(known v2 quirk) | ClaimNb max = {int(freq['ClaimNb'].max())}")

    sev = clean_severity(sev)

    lambda_hat, total_exposure, total_claims = estimate_lambda(freq)
    E_X, E_X2, SD_X, n_claims = severity_moments(sev)
    mismatch = count_mismatch(freq, sev)

    # Reconciled, severity-consistent rate (Approach 1 for the freq<->sev mismatch).
    # lambda_hat counts ALL reported claims (ClaimNb); lambda_sev counts only claims
    # that actually carry a settled euro amount (the severity rows we fit E[X] on).
    # The AGGREGATE loss S is built from paid amounts, so it must use lambda_sev --
    # otherwise E[S]=lambda*E[X] over-states the realized total by total_claims/n_claims.
    lambda_sev = n_claims / total_exposure

    calib = Calibration(
        lambda_hat=lambda_hat,
        lambda_sev=lambda_sev,
        total_exposure=total_exposure,
        n_policies=int(freq.shape[0]),
        total_claims=total_claims,
        E_X=E_X,
        E_X2=E_X2,
        SD_X=SD_X,
        n_claims=n_claims,
        mismatch_rate=mismatch,
        n_exposure_gt1=n_exposure_gt1,
        severity_model=config.SEVERITY_MODEL,
        seed=config.SEED,
    )

    # Derived compound-Poisson moments. The AGGREGATE loss uses the reconciled
    # severity-consistent rate (lambda_sev), not the frequency rate (lambda_hat).
    E_S = lambda_sev * E_X
    Var_S = lambda_sev * E_X2
    SD_S = float(np.sqrt(Var_S))
    recon_factor = total_claims / n_claims  # how much lambda_hat over-counts paid claims

    print("\n  --- CALIBRATED VALUES (replace placeholders downstream) ---")
    print(f"  lambda_hat (freq, ClaimNb)   = {lambda_hat:.5f} claims / policy-year")
    print(f"  lambda_sev (paid, w/ amount) = {lambda_sev:.5f} claims / policy-year")
    print(f"    reconciliation: {total_claims:,} reported vs {n_claims:,} paid "
          f"claims -> lambda_hat over-counts paid by {recon_factor:.3f}x")
    print(f"  total exposure   = {total_exposure:,.1f} policy-years")
    print(f"  E[X]             = EUR {E_X:,.2f}")
    print(f"  E[X^2]           = {E_X2:,.4e}")
    print(f"  SD(X)            = EUR {SD_X:,.2f}")
    print(f"  -> E[S]=lambda_sev*E[X]     = EUR {E_S:,.2f}  (per policy-year)")
    print(f"  -> Var[S]=lambda_sev*E[X^2] = {Var_S:,.4e}")
    print(f"  -> SD[S]                    = EUR {SD_S:,.2f}")
    print(f"  -> E[S]_book = lambda_sev*exposure*E[X] = EUR {E_S*total_exposure:,.0f} "
          f"(matches realized paid total)")
    print(f"  freq<->sev count mismatch rate = {mismatch:.2%}")

    # Plausibility gate on lambda.
    in_range = LAMBDA_LOW <= lambda_hat <= LAMBDA_HIGH
    print(f"  lambda in plausible range [{LAMBDA_LOW}, {LAMBDA_HIGH}]? "
          f"{'YES' if in_range else 'NO -- recheck exposure units!'}")

    # Persist for config.py to read back.
    with open(config.CALIBRATION_JSON, "w") as fh:
        json.dump(asdict(calib), fh, indent=2)
    print(f"\n  [write] {config.CALIBRATION_JSON.relative_to(config.ROOT_DIR)}")

    save_diagnostic_figure(freq, sev)
    return calib


if __name__ == "__main__":
    run()
