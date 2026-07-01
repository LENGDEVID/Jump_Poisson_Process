"""
severity.py - the reusable spliced severity model (introduced with the T3 rework).

A single light/moderate distribution cannot be both the BODY and the heavy TAIL
of motor claim sizes at once: lognormal fits the body but understates the tail by
hundreds of times (see severity_fit.py / report Section V). The fix is a SPLICED
(composite) severity built by peaks-over-threshold (POT) reasoning:

    body  (x <= u): a lognormal, fit on the sub-sample x <= u  (truncated body)
    tail  (x >  u): a Generalized Pareto (GPD) fit to the exceedances x - u

with a threshold u and exceedance probability p = P(X > u). The mixture CDF is

    F(x) = (1 - p) * F_body(x) / F_body(u)             for 0 < x <= u
    F(x) = (1 - p) + p * F_GPD(x - u; xi, beta)         for x > u

so F is continuous at u (F(u) = 1 - p, SF(u) = p). The GPD shape xi controls the
tail: the Pareto tail index is alpha = 1/xi, and

    E[X]    finite  <=>  xi < 1
    E[X^2]  finite  <=>  xi < 1/2.

For French Motor, xi ~ 0.85 (alpha ~ 1.18), so the MEAN is finite but the
VARIANCE / E[X^2] is INFINITE - which is exactly why downstream variance loadings
must fall back to the empirical (capped) moments from T2.

This object is the single severity contract the rest of the pipeline consumes:
T4 engine.py samples X via `SplicedSeverity.from_config().rvs(n, config.rng)`, and
T7 tail.py uses the GPD tail for VaR / TVaR / reinsurance. To avoid a circular
import, THIS module imports config but config never imports this module
(`from_config` just reads config's plain data fields).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.stats as st
from scipy import integrate

from src import config


@dataclass
class SplicedSeverity:
    """Lognormal body below `u`, GPD tail above `u`. All parameter tuples are full
    scipy tuples (shape..., loc, scale) so they round-trip through JSON/config."""

    u: float                       # splice threshold
    p: float                       # exceedance probability P(X > u)
    body_name: str                 # scipy name of the body distribution ("lognorm")
    body_params: tuple             # full scipy tuple, e.g. (s, 0.0, scale)
    tail_name: str                 # scipy name of the tail distribution ("genpareto")
    tail_params: tuple             # full scipy tuple, e.g. (xi, 0.0, beta)

    # -- handles to the frozen scipy distributions -------------------------- #
    @property
    def _body(self):
        return getattr(st, self.body_name)

    @property
    def _tail(self):
        return getattr(st, self.tail_name)

    @property
    def xi(self) -> float:
        """GPD shape parameter (tail heaviness). alpha = 1/xi is the Pareto index."""
        return float(self.tail_params[0])

    @property
    def _Fu(self) -> float:
        """F_body(u): the body CDF mass at the threshold (the truncation norm)."""
        return float(self._body.cdf(self.u, *self.body_params))

    # -- distribution functions -------------------------------------------- #
    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        below = (1.0 - self.p) * self._body.cdf(x, *self.body_params) / self._Fu
        above = (1.0 - self.p) + self.p * self._tail.cdf(x - self.u, *self.tail_params)
        return np.where(x <= self.u, below, above)

    def sf(self, x):
        """Survival function P(X > x) - the quantity the tail plots and VaR use."""
        x = np.asarray(x, dtype=float)
        below = 1.0 - (1.0 - self.p) * self._body.cdf(x, *self.body_params) / self._Fu
        above = self.p * self._tail.sf(x - self.u, *self.tail_params)
        return np.where(x <= self.u, below, above)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        below = (1.0 - self.p) * self._body.pdf(x, *self.body_params) / self._Fu
        above = self.p * self._tail.pdf(x - self.u, *self.tail_params)
        return np.where(x <= self.u, below, above)

    def ppf(self, q):
        """Inverse CDF. q <= 1-p lands in the (truncated) body, else in the tail."""
        q = np.asarray(q, dtype=float)
        body_q = q * self._Fu / (1.0 - self.p)                    # un-truncate
        x_body = self._body.ppf(np.clip(body_q, 0.0, 1.0), *self.body_params)
        tail_q = (q - (1.0 - self.p)) / self.p
        x_tail = self.u + self._tail.ppf(np.clip(tail_q, 0.0, 1.0), *self.tail_params)
        return np.where(q <= (1.0 - self.p), x_body, x_tail)

    def rvs(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `size` claim sizes by inverse transform, using the project's ONE
        shared seeded generator (passed in) so the whole pipeline is reproducible."""
        u01 = rng.random(size)
        return np.asarray(self.ppf(u01), dtype=float)

    # -- moments ------------------------------------------------------------ #
    def mean(self) -> float:
        """E[X] = int_0^u SF dx + p * E[GPD exceedance].  Finite iff xi < 1.
        The body part is a bounded numerical integral; the tail part is the closed
        GPD mean beta/(1-xi)."""
        if self.xi >= 1.0:
            return float("inf")
        body_int, _ = integrate.quad(lambda t: float(self.sf(t)), 0.0, self.u, limit=200)
        beta = float(self.tail_params[2])
        tail_mean = self.p * beta / (1.0 - self.xi)
        return float(body_int + tail_mean)

    def var(self) -> float:
        """Var[X]. INFINITE when xi >= 1/2 (the French Motor regime). Callers that
        need a finite variance must use the empirical capped moment instead."""
        if self.xi >= 0.5:
            return float("inf")
        m = self.mean()
        ex2 = self.second_moment()
        return float(ex2 - m * m)

    def second_moment(self) -> float:
        """E[X^2]. Finite iff xi < 1/2; otherwise infinite (heavy tail)."""
        if self.xi >= 0.5:
            return float("inf")
        body_int, _ = integrate.quad(lambda t: 2.0 * t * float(self.sf(t)),
                                     0.0, np.inf, limit=400)
        return float(body_int)

    @property
    def variance_is_finite(self) -> bool:
        return self.xi < 0.5

    # -- construction / display -------------------------------------------- #
    @classmethod
    def from_config(cls) -> "SplicedSeverity":
        """Build from the spliced contract config loaded from severity_fit.json.
        Fails loudly if T3 has not populated the spliced fields."""
        if config.SEVERITY_THRESHOLD_U is None:
            raise RuntimeError(
                "Spliced severity is not calibrated. Run `python -m src.severity_fit` "
                "(task T3) to populate the spliced block in exports/severity_fit.json."
            )
        return cls(
            u=float(config.SEVERITY_THRESHOLD_U),
            p=float(config.SEVERITY_P_EXCEED),
            body_name=config.SEVERITY_BODY_NAME,
            body_params=tuple(config.SEVERITY_BODY_PARAMS),
            tail_name=config.SEVERITY_TAIL_NAME,
            tail_params=tuple(config.SEVERITY_TAIL_PARAMS),
        )

    def summary(self) -> str:
        var_txt = f"{self.var():,.3e}" if self.variance_is_finite else "infinite (xi>=0.5)"
        return (
            f"SplicedSeverity[{self.body_name} body | {self.tail_name} tail]  "
            f"u={self.u:,.0f}  p=P(X>u)={self.p:.4f}  xi={self.xi:.3f} "
            f"(alpha=1/xi={1.0 / self.xi:.2f})  E[X]={self.mean():,.2f}  Var[X]={var_txt}"
        )
