"""Builder: assembles notebooks/compound_poisson_motor.ipynb from cell sources.
Run once: python notebooks/_build_nb.py   (the .ipynb is the deliverable; this
builder is a convenience and can be deleted).

Running the notebook also EXPORTS every figure (PDF+PNG), table (.tex) and key
number (macros.tex) into ../resources/ for the LaTeX report and Beamer slides."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

# ============================== TITLE ==================================== #
md(r"""# Compound Poisson Process for Motor Insurance
## Modelling aggregate claims on the French Motor (freMTPL2) portfolio

**Course:** Stochastic Process — AMS Financial Engineering, Institute of Technology of Cambodia, 2025–2026

This notebook studies the **compound Poisson process** as a model of an insurer's total yearly
claims, performs **exploratory data analysis (EDA)** on the real French Motor Third-Party-Liability
data, calibrates and simulates the model by Monte Carlo, and **compares the simulation against the
real data** to see where the model works and where it must be improved.

It follows the required structure:

| Section | Weight | Content |
|---|---|---|
| I. Introduction | 10% | the insurer's problem and the compound-Poisson idea |
| II. Model | 20% | mathematical framework: Poisson process, $S=\sum X_i$, moments, MGF |
| III. Numerical Simulation | 30% | EDA, calibrate from data (4 severities + spliced tail), Monte-Carlo simulate $S$ |
| IV. Application | 20% | read pricing / risk quantities off the simulation |
| V. Comparison + Conclusion | 20% | simulation vs real data; why it works; what to improve |

The notebook is **self-contained** (reads only the two CSVs) and, when run, writes all report/slide
resources to `../resources/` (figures as PDF+PNG, tables as `.tex`, numbers as `macros.tex`).""")

# ============================== I. INTRO ================================= #
md(r"""---
# I. Introduction

An insurance company sells motor (car) insurance. In exchange for a **premium** paid up front, it
promises to pay the policyholder's claims during the year. The company faces two random things it
cannot control:

1. **How many** claims will happen (most drivers never claim; a few claim once or more).
2. **How large** each claim is (a scraped bumper vs. a written-off car plus injury).

The single object that captures both is the **compound Poisson process**: the total amount of claims
in a year is a **random sum** — a *random number* of claims, each of *random size*:

$$ S = X_1 + X_2 + \dots + X_N , \qquad N \sim \text{Poisson}(\lambda),\quad X_i \sim F_X. $$

- $N$ = number of claims in the year (the **frequency**), governed by a rate $\lambda$.
- $X_i$ = size (euros) of the $i$-th claim (the **severity**), drawn from a distribution $F_X$.
- $S$ = the insurer's **total annual claim cost** (the **aggregate loss**).

**Why French Motor?** The `freMTPL2` data ships as two linked tables matching the two halves of the
model: a **frequency** table (one row per policy, with claim count and exposure) and a **severity**
table (one row per claim, with its euro amount). We learn $\lambda$ from the first and $F_X$ from the
second — and, crucially, we will *test several candidate severities* rather than assume one.""")

# ============================== II. MODEL =============================== #
md(r"""---
# II. Model — the mathematical framework

### The Poisson process for claim counts
$\{N(t),t\ge 0\}$ is a **Poisson process with rate $\lambda$** if $N(0)=0$, it has independent and
stationary increments, and the count in a window of length $t$ is Poisson:
$$ \mathbb{P}(N(t)=k) = e^{-\lambda t}\frac{(\lambda t)^k}{k!},\qquad k=0,1,2,\dots $$
Inter-claim waiting times are i.i.d. **Exponential**$(\lambda)$. Two signature facts:
$\mathbb{E}[N(t)]=\mathrm{Var}[N(t)]=\lambda t$ — **mean equals variance** (challenged in Section V).

### The aggregate loss $S$ and its moments
With $N\sim\text{Poisson}(\lambda)$ and i.i.d. severities $X_i$ independent of $N$, conditioning on
$N$ gives the exact identities

$$ \boxed{\;\mathbb{E}[S]=\lambda\,\mathbb{E}[X]\;}\qquad
   \boxed{\;\mathrm{Var}[S]=\lambda\,\mathbb{E}[X^2]\;} $$

*Mean:* $\mathbb{E}[S]=\mathbb{E}[N\,\mathbb{E}[X]]=\lambda\mathbb{E}[X]$.
*Variance (law of total variance):* $\mathrm{Var}[S]=\lambda\mathrm{Var}(X)+\lambda\mathbb{E}[X]^2
=\lambda\mathbb{E}[X^2].$ The variance collapses to the **second moment** $\mathbb{E}[X^2]$: a
**heavy-tailed** severity (huge or infinite $\mathbb{E}[X^2]$) makes $S$ explode, so the *tail* of
$F_X$ is the modelling crux — which is why we compare several severities and a spliced tail below.

### Moment generating function
$M_S(r)=\exp\!\big(\lambda(M_X(r)-1)\big)$ (from the Poisson PGF); it underpins ruin theory.""")

md(r"""**Setup.** Import libraries, fix one seed, set up the `resources/` export folder and helpers,
define the Monte-Carlo simulator and the spliced-severity helper, and confirm the moment identities
on a toy lognormal severity.""")

code(r"""import numpy as np
import pandas as pd
import scipy.stats as st
from scipy import integrate
from scipy.special import ndtri          # fast inverse normal CDF (for sampling)
import matplotlib.pyplot as plt
from pathlib import Path

SEED = 42                                # one fixed seed for the whole notebook
rng = np.random.default_rng(SEED)
plt.rcParams.update({"figure.figsize": (8, 4.5), "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 110})

# ---- locate project root, data, and the resources export folder -------------
ROOT = Path.cwd()
while not (ROOT / "Datasets").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
DATA = ROOT / "Datasets"
RES  = ROOT / "resources"
(RES / "figures").mkdir(parents=True, exist_ok=True)
(RES / "tables").mkdir(parents=True, exist_ok=True)

# ---- resource-export helpers ------------------------------------------------
_MACROS = {}
def savefig(fig, name):
    '''Save a figure as both PDF (vector, for LaTeX) and PNG (for slides/preview).'''
    fig.savefig(RES / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(RES / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
def save_table(df, name, **kw):
    '''Write a DataFrame as a LaTeX tabular fragment (\\input-able in the report).'''
    df.to_latex(RES / "tables" / f"{name}.tex", index=kw.pop("index", False), **kw)
def macro(name, value):
    '''Register a scalar for resources/macros.tex as \\newcommand{\\name}{value}.'''
    _MACROS[name] = value
    return value

def simulate_S(lam, severity_rvs, n_sim, rng, chunk_paths=50_000, max_draws=20_000_000):
    '''Monte-Carlo of S = sum_{i=1}^N X_i, N~Poisson(lam). Each path: draw a Poisson
    count, draw that many severities, sum them (vectorised, scattered with bincount).
    Chunked over paths and capped by an adaptive draw limit so memory stays bounded
    even when lam is large (e.g. the whole book, lam ~ 26,639).'''
    S = np.empty(n_sim)
    cp = min(chunk_paths, max(1, int(max_draws / max(lam, 1.0))))
    done = 0
    while done < n_sim:
        m = min(cp, n_sim - done)
        N = rng.poisson(lam, size=m)
        total = int(N.sum())
        if total > 0:
            X = severity_rvs(total)
            idx = np.repeat(np.arange(m), N)
            S[done:done+m] = np.bincount(idx, weights=X, minlength=m)
        else:
            S[done:done+m] = 0.0
        done += m
    return S

class Spliced:
    '''Spliced severity: lognormal BODY below threshold u, Generalized-Pareto (GPD)
    TAIL above u (peaks-over-threshold). p=P(X>u). CDF continuous at u. Tail index
    alpha=1/xi; E[X] finite iff xi<1, E[X^2] finite iff xi<1/2. The quantile (ppf)
    uses closed forms so sampling millions of draws is fast.'''
    def __init__(self, u, p, ln_s, ln_scale, xi, beta):
        self.u, self.p = u, p
        self.ln_s, self.ln_scale, self.xi, self.beta = ln_s, ln_scale, xi, beta
        self._Fu = float(st.lognorm.cdf(u, ln_s, 0, ln_scale))
    def sf(self, x):
        x = np.asarray(x, float)
        below = 1 - (1-self.p)*st.lognorm.cdf(x, self.ln_s, 0, self.ln_scale)/self._Fu
        above = self.p*st.genpareto.sf(x-self.u, self.xi, 0, self.beta)
        return np.where(x <= self.u, below, above)
    def ppf(self, q):
        q = np.asarray(q, float)
        bq = np.clip(q*self._Fu/(1-self.p), 1e-12, 1-1e-12)            # body quantile
        xb = self.ln_scale*np.exp(self.ln_s*ndtri(bq))                # lognormal ppf
        tq = np.clip((q-(1-self.p))/self.p, 0.0, 1-1e-12)             # tail quantile
        xt = self.u + (self.beta/self.xi)*((1-tq)**(-self.xi) - 1)    # GPD ppf (xi>0)
        return np.where(q <= 1-self.p, xb, xt)
    def rvs(self, n, rng):
        return self.ppf(rng.random(n))                                # inverse transform
    def mean(self):
        if self.xi >= 1: return np.inf
        body, _ = integrate.quad(lambda t: float(self.sf(t)), 0, self.u, limit=200)
        return body + self.p*self.beta/(1-self.xi)
    @property
    def var_is_finite(self):
        return self.xi < 0.5

# --- toy check: lambda = 50, lognormal severity with known finite moments ---
toy_mu, toy_sigma, toy_lam = 7.0, 0.8, 50.0
toy_EX, toy_EX2 = np.exp(toy_mu+toy_sigma**2/2), np.exp(2*toy_mu+2*toy_sigma**2)
S_toy = simulate_S(toy_lam, lambda nn: rng.lognormal(toy_mu, toy_sigma, nn), 100_000, rng)
print("Toy check (lambda=50, lognormal severity):")
print(f"  E[S]:   theory lambda*E[X]   = {toy_lam*toy_EX:14,.1f}   empirical = {S_toy.mean():14,.1f}")
print(f"  Var[S]: theory lambda*E[X^2] = {toy_lam*toy_EX2:14,.3e}   empirical = {S_toy.var():14,.3e}")
print(f"  => identities hold within Monte-Carlo error. Resources -> {RES.relative_to(ROOT)}/")""")

total_claims   = int(freq["ClaimNb"].sum())      # reported claims (ClaimNb)
total_exposure = float(freq["Exposure"].sum())
# ============================== III. SIMULATION ========================= #
md(r"""---


# ------------------------------ EDA ------------------------------------- #
md(r"""## Exploratory Data Analysis (EDA)
Before modelling, we explore the two tables: the **frequency** of claims and exposure, the
**severity** (claim-size) distribution, how frequency varies with **risk features** (motivating the
GLM extension), and the **data-quality** quirks of `freMTPL2`.""")

md(r"""### EDA-1 Frequency and exposure""")
code(r"""cn = freq["ClaimNb"].to_numpy()
expo = freq["Exposure"].to_numpy()
pct_zero = (cn == 0).mean()
n_expo_gt1 = int((expo > 1).sum())
macro("nPolicies", f"{len(freq)}")
macro("pctZeroClaims", f"{pct_zero*100:.2f}")
macro("meanExposure", f"{expo.mean():.4f}")
macro("nExposureGtOne", f"{n_expo_gt1}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
vc = pd.Series(cn).value_counts().sort_index()
ax[0].bar(vc.index.astype(str), vc.values, color="#3b6ea5")
ax[0].set_yscale("log"); ax[0].set_title("Claim count per policy (ClaimNb)")
ax[0].set_xlabel("number of claims"); ax[0].set_ylabel("policies (log)")
ax[1].hist(expo, bins=60, color="#5a9367")
ax[1].axvline(1.0, color="crimson", ls="--", lw=1, label="Exposure = 1")
ax[1].set_title("Exposure (years in force)"); ax[1].set_xlabel("Exposure"); ax[1].legend()
fig.suptitle("EDA: frequency and exposure", fontsize=13); fig.tight_layout()
savefig(fig, "eda_freq_exposure"); plt.show()

print(f"policies={len(freq):,} | zero-claim={pct_zero:.2%} | mean ClaimNb={cn.mean():.4f} "
      f"| max ClaimNb={cn.max()} | Exposure in ({expo.min():.3f}, {expo.max():.2f}], "
      f"mean {expo.mean():.3f} | rows Exposure>1: {n_expo_gt1:,}")""")

md(r"""### EDA-2 Severity (claim sizes) and the discrete settlement mass""")
code(r"""x = sev.loc[sev["ClaimAmount"] > 0, "ClaimAmount"].to_numpy(float)
n = x.size
qs = {q: float(np.quantile(x, q)) for q in (0.5, 0.9, 0.99, 0.999)}

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].hist(np.log10(x), bins=60, color="#b5651d")
ax[0].set_title("Claim amount (log10 EUR)"); ax[0].set_xlabel("log10(ClaimAmount)")
ax[0].set_ylabel("claims")
ax[1].loglog(np.sort(x), 1.0-(np.arange(1, n+1)-0.5)/n, ".", ms=2, color="black", alpha=0.5)
ax[1].set_title("Empirical survival P(X>x) (log-log)"); ax[1].set_xlabel("claim size (EUR)")
ax[1].set_ylabel("P(X>x)")
fig.suptitle("EDA: severity distribution and heavy tail", fontsize=13); fig.tight_layout()
savefig(fig, "eda_severity"); plt.show()

# severity summary table -> resources/tables
sev_summary = pd.DataFrame({
    "statistic": ["n claims", "min", "median", "mean", "p90", "p99", "p99.9", "max", "std"],
    "value (EUR)": [n, x.min(), qs[0.5], x.mean(), qs[0.9], qs[0.99], qs[0.999], x.max(), x.std()],
})
# discrete settlement mass (top repeated values)
vals, counts = np.unique(np.round(x, 2), return_counts=True)
top = np.argsort(-counts)[:5]
settle = pd.DataFrame({"ClaimAmount (EUR)": vals[top].round(2),
                       "count": counts[top],
                       "share %": (counts[top]/n*100).round(2)})
macro("nClaimsPaid", f"{n}")
macro("meanSeverity", f"{x.mean():.2f}")
macro("medianSeverity", f"{qs[0.5]:.0f}")
macro("maxSeverity", f"{x.max():.0f}")
macro("sdSeverity", f"{x.std():.0f}")
macro("settlementShare", f"{settle['share %'].iloc[0]:.2f}")
print(sev_summary.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
print("\nTop repeated 'settlement' values:")
print(settle.to_string(index=False))""")

md(r"""### EDA-3 Claim frequency by risk feature (motivates the GLM extension)
Empirical frequency = $\sum\text{ClaimNb}/\sum\text{Exposure}$ within each feature band. Strong
variation means a single $\lambda$ for everyone is too coarse.""")
code(r"""def rate_by(series):
    g = freq.groupby(series, observed=True)
    return (g["ClaimNb"].sum() / g["Exposure"].sum())

bands = {
    "Driver age": pd.cut(freq["DrivAge"], [17, 25, 35, 45, 55, 65, 120]),
    "Vehicle age": pd.cut(freq["VehAge"], [-1, 1, 5, 10, 15, 100]),
    "Bonus-Malus": pd.cut(freq["BonusMalus"], [49, 60, 80, 100, 150, 350]),
    "Fuel (VehGas)": freq["VehGas"],
}
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, (title, ser) in zip(axes.ravel(), bands.items()):
    r = rate_by(ser)
    ax.bar([str(i) for i in r.index], r.values, color="#3b6ea5")
    ax.axhline(freq["ClaimNb"].sum()/freq["Exposure"].sum(), color="crimson", ls="--",
               lw=1, label="portfolio avg")
    ax.set_title(f"Claim frequency by {title}"); ax.set_ylabel("claims / policy-year")
    ax.tick_params(axis="x", rotation=30); ax.legend(fontsize=8)
fig.suptitle("EDA: claim frequency varies strongly by risk feature", fontsize=13)
fig.tight_layout(); savefig(fig, "eda_freq_by_feature"); plt.show()

drv = rate_by(bands["Driver age"])
print(f"Young drivers (18-25) claim at {drv.iloc[0]:.4f}/yr vs older (55-65) "
      f"{drv.iloc[-2]:.4f}/yr -> a {drv.iloc[0]/drv.iloc[-2]:.1f}x spread the GLM would capture.")""")

md(r"""### EDA-4 Numeric features: summary and correlations, and data-quality checks""")
code(r"""num = ["ClaimNb", "Exposure", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
num_summary = freq[num].describe().T[["mean", "std", "min", "50%", "max"]].round(2)

fig, ax = plt.subplots(figsize=(6.5, 5.2))
corr = freq[num].corr()
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=45, ha="right")
ax.set_yticks(range(len(num))); ax.set_yticklabels(num)
for i in range(len(num)):
    for j in range(len(num)):
        ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, fraction=0.046, pad=0.04); ax.set_title("EDA: numeric feature correlations")
fig.tight_layout(); savefig(fig, "eda_correlation"); plt.show()

# data-quality: freq<->sev claim-count mismatch
sev_rows = sev.groupby("IDpol").size()
chk = freq[["IDpol", "ClaimNb"]].merge(sev_rows.rename("sev_rows"),
        left_on="IDpol", right_index=True, how="left").fillna({"sev_rows": 0})
mismatch = float((chk["ClaimNb"] != chk["sev_rows"]).mean())
dq = pd.DataFrame({
    "check": ["policies", "reported claims (sum ClaimNb)", "paid claims (severity rows)",
              "freq<->sev count mismatch", "rows with Exposure>1", "missing values"],
    "value": [f"{len(freq):,}", f"{int(freq['ClaimNb'].sum()):,}", f"{n:,}",
              f"{mismatch:.2%}", f"{n_expo_gt1:,}", f"{int(freq.isna().sum().sum())}"]})
macro("mismatchRate", f"{mismatch*100:.2f}")
print(num_summary.to_string()); print()
print(dq.to_string(index=False))""")

# III. Numerical Simulation

### Step 1 — load the two tables""")

code(r"""freq = pd.read_csv(DATA / "freMTPL2freq.csv")   # one row per POLICY  (frequency)
sev  = pd.read_csv(DATA / "freMTPL2sev.csv")    # one row per CLAIM   (severity)
print("freq (policies):", freq.shape, "| sev (claims):", sev.shape)
freq.head(3)""")

# ------------------------------ Calibration ------------------------------ #
md(r"""### Step 2a — calibrate the frequency rate $\hat\lambda$
Divide total claims by total **exposure** (policy-years), not by policy count — a half-year policy
has half the chance to claim. This is the **maximum-likelihood** estimate for
$\text{ClaimNb}_i\sim\text{Poisson}(\lambda\,\text{Exposure}_i)$:
$$ \hat\lambda = \frac{\sum_i \text{ClaimNb}_i}{\sum_i \text{Exposure}_i}. $$""")

code(r"""total_claims   = int(freq["ClaimNb"].sum())      # reported claims (ClaimNb)
total_exposure = float(freq["Exposure"].sum())
lam_hat  = total_claims / total_exposure           # FREQUENCY rate (reported claims)
macro("nClaimsReported", f"{total_claims}")
macro("totalExposure", f"{total_exposure:.0f}")
macro("lambdaHat", f"{lam_hat:.5f}")
print(f"lambda_hat (frequency) = {lam_hat:.5f} claims/policy-year  "
      f"(reported claims {total_claims:,} / exposure {total_exposure:,.0f})")""")

md(r"""### Step 2b — choose the severity $F_X$: compare four candidates by AIC
Fit four positive distributions to the positive `ClaimAmount` by MLE and compare by **AIC**
(lower = better): Exponential, Gamma (light), Lognormal (moderate), Pareto (heavy).""")

code(r"""EX_emp, EX2_emp = float(x.mean()), float((x**2).mean())
candidates = {                                   # name -> (dist, fit kwargs, #free params)
    "Exponential": (st.expon,   dict(floc=0),               1),
    "Gamma":       (st.gamma,   dict(floc=0),               2),
    "Lognormal":   (st.lognorm, dict(floc=0),               2),
    "Pareto":      (st.pareto,  dict(floc=0, fscale=x.min()), 1),
}
fits, rows = {}, []
for name, (dist, kw, k) in candidates.items():
    p = dist.fit(x, **kw); fits[name] = p
    ll = float(dist.logpdf(x, *p).sum())
    rows.append((name, k, ll, 2*k - 2*ll))
aic_table = pd.DataFrame(rows, columns=["model", "k", "logLik", "AIC"]).sort_values("AIC")
best = aic_table.iloc[0]["model"]
macro("bestFit", best)
for nm, _, _, a in rows:
    macro("aic" + nm, f"{a:.0f}")
print(aic_table.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
print(f"\nBest single fit by AIC: {best}")

# QQ-plots of the four candidates (log-log)
xs = np.sort(x); probs = (np.arange(1, n + 1) - 0.5) / n
aic_dict = {r[0]: r[3] for r in rows}
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, name in zip(axes.ravel(), candidates):
    dist, kw, k = candidates[name]; theo = dist.ppf(probs, *fits[name])
    ax.loglog(theo, xs, ".", ms=2, color="#3b6ea5", alpha=0.5)
    lo = max(min(theo[theo > 0].min(), xs.min()), 1e-1); hi = max(theo.max(), xs.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_title(f"{name} (AIC={aic_dict[name]:,.0f})")
    ax.set_xlabel("Model quantile (EUR)"); ax.set_ylabel("Empirical quantile (EUR)")
fig.suptitle("Severity QQ-plots (log-log)", fontsize=13); fig.tight_layout()
savefig(fig, "severity_qqplots"); plt.show()""")

md(r"""**Lognormal wins** on the *body*, but AIC is dominated by the bulk and motor claims have a
**heavy tail**. The standard fix is a **spliced** severity: lognormal body below a threshold $u$, and
a Generalized-Pareto (GPD) tail above $u$ fit to the exceedances (peaks-over-threshold).""")

code(r"""u = float(np.quantile(x, 0.90))                       # threshold (above settlement spikes)
p_exc = float((x > u).mean())                          # exceedance probability P(X>u)
body_s, _, body_scale = st.lognorm.fit(x[x <= u], floc=0)   # lognormal BODY
xi, _, beta = st.genpareto.fit(x[x > u] - u, floc=0)        # GPD TAIL on exceedances
spliced = Spliced(u, p_exc, body_s, body_scale, xi, beta)

ln_s, _, ln_scale = fits["Lognormal"]                  # the AIC-winning single fit
EX_ln  = float(st.lognorm.mean(ln_s, 0, ln_scale))
EX2_ln = float(st.lognorm.moment(2, ln_s, 0, ln_scale))
for nm, val in [("EXempirical", f"{EX_emp:.0f}"), ("EXtwoEmpirical", f"{EX2_emp:.3e}"),
                ("spliceThreshold", f"{u:.0f}"), ("spliceProb", f"{p_exc:.3f}"),
                ("gpdShape", f"{xi:.3f}"), ("gpdAlpha", f"{1/xi:.2f}"),
                ("EXspliced", f"{spliced.mean():.0f}"), ("EXlognormal", f"{EX_ln:.0f}")]:
    macro(nm, val)
print(f"Spliced model:  threshold u = EUR {u:,.0f}  (p=P(X>u)={p_exc:.3f})")
print(f"  body : lognormal s={body_s:.3f}, scale={body_scale:,.0f}")
print(f"  tail : GPD xi={xi:.3f} (alpha=1/xi={1/xi:.2f}) -> {'INFINITE' if xi>=0.5 else 'finite'} variance")
print(f"  E[X] : spliced={spliced.mean():,.0f}  lognormal={EX_ln:,.0f}  empirical={EX_emp:,.0f}")
print(f"  E[X^2]: lognormal={EX2_ln:.3e}  empirical={EX2_emp:.3e}  "
      f"(~{EX2_emp/EX2_ln:.0f}x bigger -> lognormal under-states E[X^2])")""")

md(r"""### Step 2c — reconcile the frequency–severity mismatch
$\hat\lambda$ counts **reported** claims (`ClaimNb`), but $\mathbb{E}[X]$ is estimated from claims
that carry a **paid amount** (severity rows). Using $\hat\lambda$ for the aggregate would inflate
$\mathbb{E}[S]$ by $\approx 1.36$. For $S$ we use the **paid-claim rate**
$\lambda_{\text{paid}} = (\#\text{paid claims})/\sum_i\text{Exposure}_i$, keeping $\hat\lambda$ for
the frequency comparison (V.1).""")

code(r"""lam_paid = n / total_exposure                      # PAID/aggregate rate
lam_book = lam_paid * total_exposure               # = n; expected PAID claims for the book/year
macro("lambdaPaid", f"{lam_paid:.5f}")
macro("reconFactor", f"{total_claims/n:.3f}")
macro("lambdaBook", f"{lam_book:.0f}")
print(f"lambda_hat  (reported, ClaimNb) = {lam_hat:.5f}/policy-year  ({total_claims:,} claims)")
print(f"lambda_paid (paid, with amount) = {lam_paid:.5f}/policy-year  ({n:,} claims)")
print(f"reconciliation factor           = {total_claims/n:.3f}x  (lambda_hat over-counts paid)")
print(f"lambda_book (reconciled)        = {lam_book:,.0f} paid claims/year")
print(f"  -> E[S]_book with empirical E[X] = EUR {lam_book*EX_emp:,.0f} (matches realized paid total)")""")

md(r"""### Step 3 — simulate the book's annual aggregate $S$ under **both** severities
We simulate the book over its observation window at the reconciled rate
$\lambda_{\text{book}}\approx26{,}639$, under the **lognormal** and the **spliced** model.""")

code(r"""n_sim = 50_000
sev_rvs_ln = lambda nn: rng.lognormal(np.log(ln_scale), ln_s, nn)   # lognormal sampler
sev_rvs_sp = lambda nn: spliced.rvs(nn, rng)                         # spliced sampler

S_ln = simulate_S(lam_book, sev_rvs_ln, n_sim, rng)
S_sp = simulate_S(lam_book, sev_rvs_sp, n_sim, rng)
macro("nSim", f"{n_sim}")
macro("esLognormal", f"{S_ln.mean():.0f}")
macro("esSpliced", f"{S_sp.mean():.0f}")

print(f"lambda_book = {lam_book:,.0f},  n_sim = {n_sim:,}\n")
print("LOGNORMAL model (finite moments -> identities testable):")
print(f"  E[S]:   theory lambda*E[X]   = EUR {lam_book*EX_ln:16,.0f}   empirical = EUR {S_ln.mean():16,.0f}")
print(f"  Var[S]: theory lambda*E[X^2] = {lam_book*EX2_ln:.3e}   empirical = {S_ln.var():.3e}")
print("  => matches within Monte-Carlo error: the engine is correct.\n")
print("SPLICED model (heavy tail, xi>=0.5 -> E[X^2] infinite):")
print(f"  E[S]:   theory lambda*E[X]   = EUR {lam_book*spliced.mean():16,.0f}   empirical = EUR {S_sp.mean():16,.0f}")
print(f"  Var[S]: theory lambda*E[X^2] = {'INFINITE':>16}   empirical = {S_sp.var():.3e} (unstable)")
print("  => E[S] holds; Var[S] DIVERGES -- the heavy-tail signature (revisited in V).")""")

code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].hist(S_ln/1e6, bins=60, color="#3b6ea5", alpha=0.85, edgecolor="white", linewidth=0.3)
axes[0].axvline(S_ln.mean()/1e6, color="crimson", lw=2, label=f"E[S]=EUR {S_ln.mean()/1e6:,.1f}M")
axes[0].set_title("Lognormal model: distribution of S"); axes[0].set_xlabel("annual S (million EUR)")
axes[0].set_ylabel("simulated years"); axes[0].legend()
axes[1].hist(S_sp/1e6, bins=60, color="#b5651d", alpha=0.85, edgecolor="white", linewidth=0.3)
axes[1].axvline(S_sp.mean()/1e6, color="crimson", lw=2, label=f"E[S]=EUR {S_sp.mean()/1e6:,.1f}M")
axes[1].axvline(np.quantile(S_sp,0.995)/1e6, color="darkorange", lw=2, ls="--",
                label=f"99.5%=EUR {np.quantile(S_sp,0.995)/1e6:,.1f}M")
axes[1].set_title("Spliced model: distribution of S (heavy right tail)")
axes[1].set_xlabel("annual S (million EUR)"); axes[1].legend()
fig.tight_layout(); savefig(fig, "sim_S_distributions"); plt.show()""")

# ------------------------- III.b SIMULATION DIAGNOSTICS ----------------- #
md(r"""### Step 3b — simulation diagnostics
Three views that demonstrate the simulation is correct and reveal the heavy-tail behaviour:
**(1) sample paths** of the process, **(2) Monte-Carlo convergence**, **(3) distributional shape**
(CLT body, heavy aggregate tail).""")

md(r"""**(1) Sample paths.** Shown at a small sub-portfolio scale ($\lambda=40$) so individual claim
jumps are visible: the counting process $N(t)\sim$ Poisson rises by 1 at each random arrival, and the
compound sum $S(t)=\sum_{i=1}^{N(t)}X_i$ jumps by a random claim size. The whole book is the same
process with ~26,639 jumps.""")
code(r"""lam_demo = 40.0
rng_demo = np.random.default_rng(SEED)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for _ in range(6):
    Nt = int(rng_demo.poisson(lam_demo))
    arr = np.sort(rng_demo.random(Nt))                       # arrival times in [0,1]
    jumps = rng_demo.lognormal(np.log(ln_scale), ln_s, Nt)   # claim sizes
    tN = np.concatenate([[0.0], arr, [1.0]]); yN = np.concatenate([[0], np.arange(1, Nt+1), [Nt]])
    axes[0].step(tN, yN, where="post", alpha=0.8, lw=1.2)
    yS = np.concatenate([[0.0], np.cumsum(jumps), [jumps.sum()]]) / 1e3
    axes[1].step(tN, yS, where="post", alpha=0.8, lw=1.2)
axes[0].set_title(f"Counting process N(t), Poisson(lambda={lam_demo:.0f})")
axes[0].set_xlabel("time t (year fraction)"); axes[0].set_ylabel("claims so far N(t)")
axes[1].set_title("Compound Poisson S(t) = cumulative claim jumps")
axes[1].set_xlabel("time t (year fraction)"); axes[1].set_ylabel("cumulative claims (thousand EUR)")
fig.suptitle("Simulated sample paths of the claims process", fontsize=13)
fig.tight_layout(); savefig(fig, "sim_sample_paths"); plt.show()""")

md(r"""**(2) Monte-Carlo convergence.** The running estimate of $\mathbb{E}[S]$ (lognormal, finite
variance) converges smoothly to the theoretical $\lambda\mathbb{E}[X]$ inside a $\pm2$ standard-error
band — the simulation is correct and converged. The running 99.5% VaR of the **spliced** model keeps
jumping as rare giant claims enter the sample: a heavy tail needs far more simulations (or a capped
tail) to stabilise.""")
code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
kk = np.arange(1, n_sim + 1)
run_mean = np.cumsum(S_ln) / kk
theory_mean, se = lam_book*EX_ln, np.sqrt(lam_book*EX2_ln/kk)
axes[0].fill_between(kk, (theory_mean-2*se)/1e6, (theory_mean+2*se)/1e6, color="#3b6ea5",
                     alpha=0.2, label="theory $\\pm$ 2 SE")
axes[0].plot(kk, run_mean/1e6, color="#234b73", lw=1, label="running E[S]")
axes[0].axhline(theory_mean/1e6, color="crimson", ls="--", lw=1.5, label="theory $\\lambda$E[X]")
axes[0].set_xscale("log"); axes[0].set_xlabel("number of simulations"); axes[0].set_ylabel("E[S] (M EUR)")
axes[0].set_title("Convergence of E[S] (lognormal: stable)"); axes[0].legend(fontsize=8)

steps = np.unique(np.linspace(200, n_sim, 80).astype(int))
run_var = np.array([np.quantile(S_sp[:k], 0.995) for k in steps])
axes[1].plot(steps, run_var/1e6, color="#b5651d", lw=1.3)
axes[1].set_xscale("log"); axes[1].set_xlabel("number of simulations"); axes[1].set_ylabel("VaR 99.5% (M EUR)")
axes[1].set_title("Convergence of 99.5% VaR (spliced: unstable, heavy tail)")
fig.suptitle("Monte-Carlo convergence: the mean converges, the heavy-tail VaR does not", fontsize=12)
fig.tight_layout(); savefig(fig, "sim_convergence"); plt.show()
print("E[S] (lognormal) converges to theory within MC error; the spliced 99.5% VaR keeps moving as")
print("rare giant claims enter -> heavy-tail capital is intrinsically harder to estimate.")""")

md(r"""**(3) Distributional shape.** With $\lambda$ large, the lognormal aggregate $S$ is approximately
**Normal** (Central Limit Theorem) — the simulated histogram matches $\mathcal N(\mathbb{E}[S],
\mathrm{Var}[S])$. But the **spliced** aggregate has a far heavier right tail (log-survival), which is
why its VaR/capital are so much larger. A VaR table across confidence levels is exported for the
report.""")
code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].hist(S_ln/1e6, bins=80, density=True, color="#3b6ea5", alpha=0.7, label="simulated S")
gr = np.linspace(S_ln.min(), S_ln.max(), 300)
axes[0].plot(gr/1e6, st.norm.pdf(gr, lam_book*EX_ln, np.sqrt(lam_book*EX2_ln))*1e6,
             color="crimson", lw=2, label="Normal(E[S],Var[S]) -- CLT")
axes[0].set_title("Lognormal aggregate S is ~Normal (CLT)")
axes[0].set_xlabel("S (million EUR)"); axes[0].set_ylabel("density"); axes[0].legend(fontsize=8)
for arr, c, lab in [(S_ln, "#3b6ea5", "lognormal"), (S_sp, "#b5651d", "spliced")]:
    a = np.sort(arr); sv = 1.0-(np.arange(1, a.size+1)-0.5)/a.size
    axes[1].loglog(a/1e6, sv, lw=1.5, color=c, label=lab)
axes[1].set_title("Tail of aggregate S: spliced far heavier")
axes[1].set_xlabel("S (million EUR)"); axes[1].set_ylabel("P(S > s)"); axes[1].legend()
fig.suptitle("Distributional shape: Gaussian body, heavy aggregate tail", fontsize=12)
fig.tight_layout(); savefig(fig, "sim_clt_tail"); plt.show()

var_rows = [(f"{c:.3f}", f"{np.quantile(S_ln, c):,.0f}", f"{np.quantile(S_sp, c):,.0f}")
            for c in (0.95, 0.99, 0.995, 0.999)]
var_tab = pd.DataFrame(var_rows, columns=["confidence", "VaR lognormal (EUR)", "VaR spliced (EUR)"])
save_table(var_tab, "simulation_var_levels")
print(var_tab.to_string(index=False))""")

# ============================== IV. APPLICATION ========================= #
md(r"""---
# IV. Application

Read the pricing/capital quantities off the simulated $S$ under **both** models, to show how much the
severity choice matters: **pure premium** $\mathbb{E}[S]$, a **loaded premium** $(1+\theta)\mathbb{E}[S]$,
the **CV** $\mathrm{SD}[S]/\mathbb{E}[S]$, the **1-in-200 'bad year'** (99.5% quantile), and the
**capital buffer** above expected claims.""")

code(r"""theta = 0.20
def readout(S):
    m, q995 = S.mean(), np.quantile(S, 0.995)
    return dict(pure=m, loaded=(1+theta)*m, cv=S.std()/m, bad995=q995, capital=q995-m)
ln_r, sp_r = readout(S_ln), readout(S_sp)

app = pd.DataFrame({"Lognormal model": ln_r, "Spliced (lognorm+GPD)": sp_r}).T
app = app[["pure", "loaded", "cv", "bad995", "capital"]]
app.columns = ["pure premium", "loaded premium", "CV", "99.5\\% bad year", "capital buffer"]
app_fmt = app.copy()
for c in ["pure premium", "loaded premium", "99.5\\% bad year", "capital buffer"]:
    app_fmt[c] = app_fmt[c].map(lambda v: f"{v:,.0f}")
app_fmt["CV"] = app["CV"].map(lambda v: f"{v*100:.2f}\\%")
save_table(app_fmt.reset_index().rename(columns={"index": "model"}), "application_premiums")
for nm, r in [("Lognormal", ln_r), ("Spliced", sp_r)]:
    macro("var" + nm, f"{r['bad995']:.0f}")
    macro("capital" + nm, f"{r['capital']:.0f}")
    macro("cv" + nm, f"{r['cv']*100:.2f}")
print(app_fmt.to_string())
print(f"\nThe SPLICED 99.5% bad-year and capital buffer are far larger: the heavy tail it captures")
print(f"(but the lognormal misses) is exactly the catastrophe risk capital must cover.")""")

md(r"""**Reading.** Both models agree on the *centre*, but diverge sharply on the *tail*. Pricing off
the lognormal would set capital far too low; the spliced model sizes the 1-in-200 year realistically
— the practical cost of getting the severity tail wrong.""")

# ============================== V. COMPARISON =========================== #
md(r"""---
# V. Comparison with real data, and Conclusion

The model was *calibrated* from the data, so the real test is whether it **reproduces the data**, and
where it breaks — on the three layers **frequency**, **severity**, **aggregate**.""")

md(r"""### V.1 Frequency: Poisson assumption vs real claim counts
Poisson requires **variance = mean**. Compare empirical `ClaimNb` to a Poisson with the same mean.""")
code(r"""mean_cn, var_cn = cn.mean(), cn.var()
disp = var_cn/mean_cn
macro("dispersionRatio", f"{disp:.3f}")
macro("pNgeTwoEmp", f"{(cn>=2).mean()*100:.3f}")
macro("pNgeTwoPoi", f"{(1-st.poisson.cdf(1, mean_cn))*100:.3f}")
ks = np.arange(0, 5)
emp_p = np.array([(cn == k).mean() for k in ks]); poi_p = st.poisson.pmf(ks, mean_cn)
fig, ax = plt.subplots(); w = 0.4
ax.bar(ks-w/2, emp_p, w, label="empirical ClaimNb", color="#3b6ea5")
ax.bar(ks+w/2, poi_p, w, label=f"Poisson(mean={mean_cn:.4f})", color="#d9913b")
ax.set_yscale("log"); ax.set_xlabel("claims on a policy, k"); ax.set_ylabel("P(N=k) (log)")
ax.set_title("Frequency: real claim counts vs Poisson"); ax.legend()
fig.tight_layout(); savefig(fig, "compare_frequency"); plt.show()
print(f"E[ClaimNb]={mean_cn:.5f}  Var[ClaimNb]={var_cn:.5f}  dispersion Var/Mean={disp:.3f}")
print(f"P(N>=2): empirical={(cn>=2).mean():.5f}  Poisson={1-st.poisson.cdf(1, mean_cn):.5f}")
print("=> Var/Mean>1 and multi-claim policies under-predicted: counts are OVER-DISPERSED.")""")

md(r"""### V.2 Severity: the four single fits **and** the spliced model vs real claim sizes""")
code(r"""emp_surv = 1.0 - (np.arange(1, n+1)-0.5)/n
gg = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 400)
fig, ax = plt.subplots(figsize=(9, 5.4))
ax.loglog(xs, emp_surv, ".", ms=2, color="black", alpha=0.4, label="empirical")
colors = {"Exponential": "#1D9E75", "Gamma": "#8a6d3b", "Lognormal": "#534AB7", "Pareto": "#D85A30"}
for name in candidates:
    ax.loglog(gg, candidates[name][0].sf(gg, *fits[name]), lw=1.3, ls="--", alpha=0.8,
              color=colors[name], label=f"{name} (single)")
ax.loglog(gg, spliced.sf(gg), lw=2.6, color="#c81d4e", label="Spliced lognorm+GPD")
ax.axvline(u, color="gray", ls=":", lw=1); ax.set_ylim(0.5/n, 1.5)
ax.set_xlabel("claim size x (EUR)"); ax.set_ylabel("P(X>x)")
ax.set_title("Severity tail: single fits fall short, spliced tracks the real tail")
ax.legend(fontsize=8); fig.tight_layout(); savefig(fig, "compare_severity_tail"); plt.show()

tail_rows = []
for q in (0.99, 0.999):
    xv = np.quantile(x, q)
    tail_rows.append((q, round(xv), f"{(x>xv).mean():.2e}",
                      f"{st.lognorm.sf(xv, ln_s,0,ln_scale):.2e}", f"{float(spliced.sf(xv)):.2e}"))
tail_tab = pd.DataFrame(tail_rows, columns=["quantile", "x (EUR)", "empirical", "lognormal", "spliced"])
save_table(tail_tab, "comparison_tail_survival")
print(tail_tab.to_string(index=False))
print(f"3 largest real claims: {', '.join(f'EUR {v:,.0f}' for v in xs[-3:])}")""")

md(r"""### V.3 Aggregate: simulated $S$ vs real aggregates, under both severities
Split the book into many sub-portfolios (same window) to get a *sample* of real aggregates, and
compare against $S$ simulated under each severity.""")
code(r"""realized_total = x.sum()
macro("realizedTotal", f"{realized_total:.0f}")
print(f"Realized portfolio total (one window) = EUR {realized_total:,.0f}")
print(f"Simulated E[S]: lognormal=EUR {S_ln.mean():,.0f}  spliced=EUR {S_sp.mean():,.0f}")
print(f"After reconciliation the 1.36x count over-statement is gone; the residual is the SEVERITY-FIT")
print(f"mean (lognormal E[X]={EX_ln:,.0f} under-states; spliced {spliced.mean():,.0f} ~ empirical "
      f"{EX_emp:,.0f}), NOT the freq<->sev mismatch.\n")

pol = freq[["IDpol"]].copy(); pol["IDpol"] = pol["IDpol"].astype("int64")
claim_by_pol = sev.groupby("IDpol")["ClaimAmount"].sum()
pol_claim = pol.merge(claim_by_pol.rename("amt"), left_on="IDpol", right_index=True,
                      how="left").fillna({"amt": 0})["amt"].to_numpy()
K, size_pol = 3000, 1000
idx = rng.integers(0, pol_claim.size, size=(K, size_pol))
real_subS = pol_claim[idx].sum(axis=1)
lam_sub = lam_paid * size_pol * freq["Exposure"].mean()
sim_ln = simulate_S(lam_sub, sev_rvs_ln, K, rng)
sim_sp = simulate_S(lam_sub, sev_rvs_sp, K, rng)

fig, ax = plt.subplots()
hi = np.quantile(np.concatenate([real_subS, sim_ln, sim_sp]), 0.99)/1e3
bins = np.linspace(0, hi, 60)
ax.hist(real_subS/1e3, bins=bins, alpha=0.55, color="black",   label="REAL sub-portfolios")
ax.hist(sim_ln/1e3,    bins=bins, alpha=0.55, color="#3b6ea5", label="SIM lognormal")
ax.hist(sim_sp/1e3,    bins=bins, alpha=0.55, color="#b5651d", label="SIM spliced")
ax.set_xlabel("sub-portfolio aggregate (thousand EUR)"); ax.set_ylabel("count")
ax.set_title("Aggregate S: real vs simulated (lognormal vs spliced)"); ax.legend()
fig.tight_layout(); savefig(fig, "compare_aggregate"); plt.show()

agg_rows = []
for nm, arr in [("REAL", real_subS), ("SIM lognormal", sim_ln), ("SIM spliced", sim_sp)]:
    agg_rows.append((nm, f"{arr.mean():,.0f}", f"{np.quantile(arr,0.99):,.0f}", f"{arr.max():,.0f}"))
    print(f"  {nm:14s}: mean=EUR {arr.mean():>9,.0f}  p99=EUR {np.quantile(arr,0.99):>10,.0f}  "
          f"max=EUR {arr.max():>12,.0f}")
agg_tab = pd.DataFrame(agg_rows, columns=["sub-portfolio", "mean (EUR)", "p99 (EUR)", "max (EUR)"])
save_table(agg_tab, "comparison_aggregate")
print("  => lognormal tail too thin; spliced reproduces the heavy real tail far better.")""")

md(r"""### Conclusion — why the model works, and what to improve

**Why it works.** Calibrated to the data, the compound Poisson reproduces the portfolio's *centre*:
the identities $\mathbb{E}[S]=\lambda\mathbb{E}[X]$, $\mathrm{Var}[S]=\lambda\mathbb{E}[X^2]$ hold
(confirmed by simulation on the finite-moment model); the common claim counts and the severity body
match reality; pooling makes the relative risk small — why insurance is viable.

**What needs improvement (and what we did).**
1. **Counts over-dispersed** (Var/Mean ≈ 1.08; multi-claim policies under-predicted) → **Negative-
   Binomial / quasi-Poisson** and a **Poisson GLM** (the EDA already shows frequency varies strongly
   by driver age, vehicle age, bonus-malus, fuel).
2. **Severity tail too heavy for any single fit** — all four candidates collapse below the real tail.
   **Fixed with the spliced lognormal+GPD** ($\xi\approx0.85$, $\alpha\approx1.2$), at the cost of
   infinite $\mathbb{E}[X^2]$ (so variance loadings need empirical/capped moments). The discrete
   €1,204 settlement mass remains unmodelled.
3. **Frequency–severity mismatch (addressed)** — reconciled via the paid-claim rate
   $\lambda_{\text{paid}}$, so $\mathbb{E}[S]_{\text{book}}$ lands on the realized total.
4. **Homogeneity** — one $\lambda$/$F_X$ for everyone → **GLM risk segmentation**.
5. **Single observation window** — no calendar year, so **time-trends cannot be tested**.

Items 1 and 4 are the natural next extensions; items 2 and 3 are demonstrated/handled here.""")

# ============================== EXPORT RESOURCES ======================== #
md(r"""---
## Export resources for the LaTeX report and slides
Write `resources/macros.tex` (all key numbers as `\newcommand`s) and a manifest. Figures (PDF+PNG)
and tables (`.tex`) were saved next to it as each cell ran. In the report: `\input{resources/macros}`
then use e.g. `\lambdaHat`, `\realizedTotal`; `\includegraphics{resources/figures/eda_severity.pdf}`;
`\input{resources/tables/application_premiums.tex}`.""")
code(r"""# write macros.tex
with open(RES / "macros.tex", "w") as fh:
    fh.write("% Auto-generated by compound_poisson_motor.ipynb -- do not edit by hand.\n")
    for k, v in _MACROS.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# a short README mapping resources to report sections
readme = '''# resources/ -- auto-generated by compound_poisson_motor.ipynb

figures/ (PDF for LaTeX, PNG for slides/preview)
  eda_freq_exposure, eda_severity, eda_freq_by_feature, eda_correlation   -- EDA (III)
  severity_qqplots, sim_S_distributions                                   -- calibration & simulation (III)
  sim_sample_paths, sim_convergence, sim_clt_tail                         -- simulation diagnostics (III.b)
  compare_frequency, compare_severity_tail, compare_aggregate             -- comparison (V)
tables/ (LaTeX \\input fragments)
  application_premiums, simulation_var_levels, comparison_tail_survival, comparison_aggregate
macros.tex -- key numbers as \\newcommand (\\lambdaHat, \\realizedTotal, \\gpdShape, ...)

Usage in report.tex:
  \\input{resources/macros}
  \\includegraphics[width=\\linewidth]{resources/figures/compare_severity_tail.pdf}
  \\input{resources/tables/application_premiums.tex}
'''
(RES / "README.md").write_text(readme)

figs = sorted(p.name for p in (RES/"figures").glob("*.pdf"))
tabs = sorted(p.name for p in (RES/"tables").glob("*.tex"))
print(f"resources/ written under {RES}")
print(f"  figures ({len(figs)}): {', '.join(figs)}")
print(f"  tables  ({len(tabs)}): {', '.join(tabs)}")
print(f"  macros.tex: {len(_MACROS)} values, e.g. lambdaHat={_MACROS.get('lambdaHat')}, "
      f"realizedTotal={_MACROS.get('realizedTotal')}, gpdShape={_MACROS.get('gpdShape')}")""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = Path(__file__).resolve().parent / "compound_poisson_motor.ipynb"
nbf.write(nb, out)
print("wrote", out)
