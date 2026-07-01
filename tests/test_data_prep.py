"""
Unit test for T2 (data_prep.py).

Acceptance criterion: the calibrated portfolio claim rate lambda_hat lands in a
plausible motor-TPL range, and the freq<->sev count mismatch rate is a valid
proportion. Running the test also confirms the calibration artefact is written
and that config.py reads the real (non-placeholder) values back.

Run:  python -m tests.test_data_prep      (or: python -m pytest tests/)
"""

from __future__ import annotations

import importlib

from src import config, data_prep


def test_calibration_acceptance() -> None:
    calib = data_prep.run()

    # 1. lambda_hat in the plausible motor-TPL window.
    assert data_prep.LAMBDA_LOW <= calib.lambda_hat <= data_prep.LAMBDA_HIGH, (
        f"lambda_hat={calib.lambda_hat:.5f} outside "
        f"[{data_prep.LAMBDA_LOW}, {data_prep.LAMBDA_HIGH}]"
    )

    # 2. Mismatch rate is a valid proportion and was actually computed.
    assert 0.0 <= calib.mismatch_rate <= 1.0

    # 3. Severity moments are positive and consistent (E[X^2] >= E[X]^2).
    assert calib.E_X > 0 and calib.E_X2 > 0
    assert calib.E_X2 >= calib.E_X ** 2 - 1e-6

    # 3b. Freq<->sev reconciliation (Approach 1): the paid-claim rate is positive,
    #     strictly below the frequency rate, and consistent with the paid count.
    assert 0.0 < calib.lambda_sev < calib.lambda_hat
    assert abs(calib.lambda_sev * calib.total_exposure - calib.n_claims) < 1.0

    # 4. No placeholder leakage: after reloading, config exposes the REAL values,
    #    not the illustrative lambda=100 / E[X]=2000.
    reloaded = importlib.reload(config)
    assert reloaded.LAMBDA is not None and abs(reloaded.LAMBDA - calib.lambda_hat) < 1e-9
    assert reloaded.LAMBDA != 100 and reloaded.E_X != 2000
    assert reloaded.E_S is not None and reloaded.SD_S is not None

    # 4b. The aggregate moments use the RECONCILED rate (lambda_sev), not lambda_hat,
    #     so E[S]_book lands on the realized paid total instead of over-stating it.
    assert reloaded.LAMBDA_SEV is not None
    assert abs(reloaded.E_S - reloaded.LAMBDA_SEV * reloaded.E_X) < 1e-6
    assert reloaded.E_S < reloaded.LAMBDA * reloaded.E_X   # strictly below the inflated value

    print("PASS test_calibration_acceptance: "
          f"lambda_freq={calib.lambda_hat:.5f}, lambda_sev={calib.lambda_sev:.5f}, "
          f"E[X]={calib.E_X:,.2f}, mismatch={calib.mismatch_rate:.2%}")


if __name__ == "__main__":
    test_calibration_acceptance()
