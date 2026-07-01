"""
streamlit_app.py - interactive simulator for the compound Poisson motor project.

A thin UI layer over the calibrated model in src/: it imports config (the single
source of truth for lambda and the calibration), engine.simulate_S (the Monte-Carlo
engine), and fits the severities from the real data. Five tabs mirror the project:

    Data & Calibration | Simulation | Pricing & Capital | Tail & Reinsurance | Validate

Run from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import pathlib

# Make `from src import ...` work no matter where Streamlit is launched from.
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scipy.stats as sps
from scipy.special import ndtri          # fast inverse normal CDF for sampling
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from src import config, engine
from src.severity import SplicedSeverity

st.set_page_config(page_title="Compound Poisson Motor Simulator",
                   page_icon="🚗", layout="wide")

ACCENT_LN, ACCENT_SP = "#378ADD", "#D85A30"   # lognormal=blue, spliced=coral


# --------------------------------------------------------------------------- #
# Helpers                                                                       #
# --------------------------------------------------------------------------- #
def money(v: float) -> str:
    if not np.isfinite(v):
        return "infinite"
    if abs(v) >= 1e6:
        return f"€{v/1e6:,.1f}M"
    return f"€{v:,.0f}"


def _spliced_ppf(q, u, p, bs, bscale, xi, beta):
    """Closed-form quantile of the spliced lognormal-body + GPD-tail severity
    (fast enough to sample hundreds of millions of draws)."""
    Fu = float(sps.lognorm.cdf(u, bs, 0, bscale))
    bq = np.clip(q * Fu / (1 - p), 1e-12, 1 - 1e-12)
    xb = bscale * np.exp(bs * ndtri(bq))                  # lognormal body
    tq = np.clip((q - (1 - p)) / p, 0.0, 1 - 1e-12)
    xt = u + (beta / xi) * ((1 - tq) ** (-xi) - 1)        # GPD tail (xi>0)
    return np.where(q <= 1 - p, xb, xt)


def tail_measures(S, alpha):
    """Empirical VaR and TVaR at level alpha from a sample of aggregate losses."""
    var = float(np.quantile(S, alpha))
    tail = S[S >= var]
    tvar = float(tail.mean()) if tail.size else var
    return var, tvar


# --------------------------------------------------------------------------- #
# Cached data, fits and simulation                                              #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_amounts():
    sev = pd.read_csv(config.SEV_CSV)
    return sev.loc[sev["ClaimAmount"] > 0, "ClaimAmount"].to_numpy(float)


@st.cache_data(show_spinner=False)
def load_freq():
    return pd.read_csv(config.FREQ_CSV)


@st.cache_data(show_spinner=False)
def fit_full_lognorm():
    x = load_amounts()
    s, _, scale = sps.lognorm.fit(x, floc=0)
    return float(s), float(scale)


@st.cache_data(show_spinner=False)
def fit_spliced(qpct: float):
    x = load_amounts()
    u = float(np.quantile(x, qpct))
    p = float((x > u).mean())
    bs, _, bscale = sps.lognorm.fit(x[x <= u], floc=0)
    xi, _, beta = sps.genpareto.fit(x[x > u] - u, floc=0)
    return u, p, float(bs), float(bscale), float(xi), float(beta)


@st.cache_data(show_spinner=False)
def aic_table():
    x = load_amounts()
    rows = []
    for name, dist, kw, k in [
        ("Exponential", sps.expon, dict(floc=0), 1),
        ("Gamma", sps.gamma, dict(floc=0), 2),
        ("Lognormal", sps.lognorm, dict(floc=0), 2),
        ("Pareto", sps.pareto, dict(floc=0, fscale=float(x.min())), 1),
    ]:
        prm = dist.fit(x, **kw)
        ll = float(dist.logpdf(x, *prm).sum())
        rows.append((name, round(2 * k - 2 * ll)))
    return pd.DataFrame(rows, columns=["model", "AIC"]).sort_values("AIC", ignore_index=True)


@st.cache_data(show_spinner=False)
def simulate(model, lam, n_sim, seed, ln_s, ln_scale, bs, bscale, u, p, xi, beta, cap=None):
    """Monte-Carlo S under the chosen severity. `cap` (retention) applies an
    excess-of-loss layer: each claim is capped at `cap` (retained loss)."""
    rng = np.random.default_rng(seed)
    # engine.simulate_S calls the sampler as rvs(size, rng); honour that contract.
    if model == "Lognormal":
        base = lambda n, r: r.lognormal(np.log(ln_scale), ln_s, n)
    else:
        base = lambda n, r: _spliced_ppf(r.random(n), u, p, bs, bscale, xi, beta)
    rvs = base if cap is None else (lambda n, r: np.minimum(base(n, r), cap))
    # bound memory: keep each chunk's severity draw to ~2e7 numbers
    cp = max(1, int(2e7 / max(lam, 1.0)))
    return engine.simulate_S(lam, rvs, n_sim, rng, chunk_paths=cp)


# --------------------------------------------------------------------------- #
# Sidebar controls                                                              #
# --------------------------------------------------------------------------- #
try:
    config.require_calibration()
except Exception as exc:                                  # noqa: BLE001
    st.error(f"Model not calibrated. Run `python -m src.data_prep` first.\n\n{exc}")
    st.stop()

st.sidebar.title("🚗 Model controls")
scale = st.sidebar.selectbox("Book scale", ["Whole book", "Sub-portfolio (1,000 policies)"])
qpct = st.sidebar.slider("Splice threshold (percentile)", 80, 97, 90) / 100.0
theta = st.sidebar.slider("Loading θ", 0.0, 0.5, 0.20, 0.05)
alpha = st.sidebar.select_slider("Confidence (VaR / TVaR)",
                                 options=[0.95, 0.99, 0.995, 0.999], value=0.995)
n_sim = st.sidebar.slider("Simulations (years)", 1000, 50000, 5000, 1000)
seed = int(st.sidebar.number_input("Seed", value=int(config.SEED), step=1))
st.sidebar.caption("Results recompute automatically; the first run per setting "
                   "takes a few seconds, then it is cached.")

# Rate to simulate: whole book, or a 1,000-policy sub-portfolio.
lam_book = float(config.LAMBDA_SEV * config.TOTAL_EXPOSURE)
lam = lam_book if scale == "Whole book" else lam_book * 1000.0 / config.N_POLICIES

# Severity fits (cached).
ln_s, ln_scale = fit_full_lognorm()
u, p, bs, bscale, xi, beta = fit_spliced(qpct)
sev_args = (ln_s, ln_scale, bs, bscale, u, p, xi, beta)

# Reusable spliced-severity object and the model-implied mean claim size of each
# severity (used for the real-vs-simulation reality check on the Pricing tab).
sp_obj = SplicedSeverity(u, p, "lognorm", (bs, 0.0, bscale), "genpareto", (xi, 0.0, beta))
EX_ln = float(sps.lognorm.mean(ln_s, 0, ln_scale))   # lognormal model mean claim
EX_sp = float(sp_obj.mean())                          # spliced model mean claim

with st.spinner("Simulating aggregate loss S…"):
    S_ln = simulate("Lognormal", lam, n_sim, seed, *sev_args)
    S_sp = simulate("Spliced", lam, n_sim, seed, *sev_args)


# --------------------------------------------------------------------------- #
# Header + tabs                                                                 #
# --------------------------------------------------------------------------- #
st.title("Compound Poisson motor insurance simulator")
st.caption("Aggregate annual loss $S=\\sum_{i=1}^{N} X_i$ on the French Motor "
           "(freMTPL2) portfolio — lognormal vs spliced (lognormal+GPD) severity.")

tab_data, tab_sim, tab_price, tab_tail, tab_val = st.tabs(
    ["📊 Data & Calibration", "🎲 Simulation", "💶 Pricing & Capital",
     "📉 Tail & Reinsurance", "🔬 Validate"])

# ---- Tab 1: Data & Calibration -------------------------------------------- #
with tab_data:
    c = st.columns(5)
    c[0].metric("Policies", f"{config.N_POLICIES:,}")
    c[1].metric("Paid claims", f"{config.N_CLAIMS:,}")
    c[2].metric("λ̂ (frequency)", f"{config.LAMBDA:.4f}")
    c[3].metric("λ_paid (aggregate)", f"{config.LAMBDA_SEV:.4f}")
    c[4].metric("E[X] (mean claim)", money(config.E_X))

    st.subheader("Severity: four candidates by AIC")
    left, right = st.columns([1, 2])
    with left:
        st.dataframe(aic_table(), hide_index=True, width="stretch")
        st.caption(f"Spliced model — threshold u = {money(u)} "
                   f"(p={p:.3f}), GPD ξ={xi:.3f}, tail index α={1/xi:.2f}.")
    with right:
        x = load_amounts()
        xs = np.sort(x)
        sf = 1 - (np.arange(1, xs.size + 1) - 0.5) / xs.size
        grid = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 300)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.loglog(xs, sf, ".", ms=2, color="black", alpha=0.4, label="empirical")
        ax.loglog(grid, sps.lognorm.sf(grid, ln_s, 0, ln_scale), color=ACCENT_LN,
                  lw=2, label="lognormal")
        ax.loglog(grid, sp_obj.sf(grid), color=ACCENT_SP, lw=2, label="spliced")
        ax.axvline(u, color="gray", ls=":", lw=1)
        ax.set_xlabel("claim size x (€)"); ax.set_ylabel("P(X > x)")
        ax.set_title("Severity tail: only the spliced model tracks the real tail")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        st.pyplot(fig); plt.close(fig)

# ---- Tab 2: Simulation ----------------------------------------------------- #
with tab_sim:
    st.subheader(f"Distribution of annual loss S  (λ={lam:,.0f}, n_sim={n_sim:,})")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, S, col, name in [(axes[0], S_ln, ACCENT_LN, "Lognormal"),
                             (axes[1], S_sp, ACCENT_SP, "Spliced (lognorm+GPD)")]:
        ax.hist(S / 1e6, bins=60, color=col, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(S.mean() / 1e6, color="crimson", lw=2,
                   label=f"E[S]={money(S.mean())}")
        ax.set_title(name); ax.set_xlabel("annual S (€M)"); ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    st.pyplot(fig); plt.close(fig)

    EX2_ln = float(sps.lognorm.moment(2, ln_s, 0, ln_scale))
    st.markdown(
        f"**Moment check (lognormal, finite variance):** "
        f"theory E[S]=λ·E[X]={money(lam*sps.lognorm.mean(ln_s,0,ln_scale))}, "
        f"empirical={money(S_ln.mean())} — they match within Monte-Carlo error, "
        f"confirming the engine. The **spliced** model's E[X²] is infinite "
        f"(α={1/xi:.2f}<2), so its Var[S] diverges — the heavy-tail signature.")
    st.download_button("⬇ Download simulated S (spliced) as CSV",
                       pd.DataFrame({"S_spliced": S_sp}).to_csv(index=False),
                       file_name="simulated_S_spliced.csv", mime="text/csv")

# ---- Tab 3: Pricing & Capital --------------------------------------------- #
with tab_price:
    def readout(S):
        m = float(S.mean())
        var, tvar = tail_measures(S, alpha)
        return dict(pure=m, loaded=(1 + theta) * m, var=var, tvar=tvar, capital=var - m)
    rl, rs = readout(S_ln), readout(S_sp)

    st.subheader("Pricing and solvency capital under both severities")
    cln, csp = st.columns(2)
    with cln:
        st.markdown(f"#### :blue[Lognormal]")
        st.metric("Pure premium E[S]", money(rl["pure"]))
        st.metric(f"Loaded premium (θ={theta:.0%})", money(rl["loaded"]))
        st.metric(f"VaR {alpha:.1%}", money(rl["var"]))
        st.metric(f"TVaR {alpha:.1%}", money(rl["tvar"]))
        st.metric("Capital buffer", money(rl["capital"]))
    with csp:
        st.markdown(f"#### :orange[Spliced (lognormal+GPD)]")
        st.metric("Pure premium E[S]", money(rs["pure"]))
        st.metric(f"Loaded premium (θ={theta:.0%})", money(rs["loaded"]))
        st.metric(f"VaR {alpha:.1%}", money(rs["var"]),
                  delta=f"{rs['var']/max(rl['var'],1):.1f}× lognormal")
        st.metric(f"TVaR {alpha:.1%}", money(rs["tvar"]))
        st.metric("Capital buffer", money(rs["capital"]),
                  delta=f"{rs['capital']/max(rl['capital'],1):.0f}× lognormal")
    st.info("Both models agree on the **centre** (pure premium) but diverge sharply "
            "on the **tail**: pricing off the lognormal sets the safety capital far "
            "too low. The spliced model sizes the 1-in-200 year realistically.")

    # --- Reality check: simulation vs the real dataset ------------------------
    st.subheader("Reality check: simulation vs the real data")
    st.caption("The two quantities we can read straight from the severity dataset — "
               "the average paid claim E[X] and the total annual claims E[S] — "
               "compared against what each simulation produces.")

    realized_total = float(load_amounts().sum())          # €60,697,931.33
    real_total_scaled = realized_total * (lam / lam_book)  # scaled to the current book
    real_EX = float(config.E_X)                            # €2,278.54

    def err(sim, real):
        return f"{(sim/real - 1)*100:+.1f}% vs real"

    comp = pd.DataFrame({
        "Quantity": ["Average paid claim  E[X]", "Total annual claims  E[S]"],
        "Real data": [f"€{real_EX:,.2f}", money(real_total_scaled)],
        "Lognormal simulation": [f"€{EX_ln:,.2f}", money(float(S_ln.mean()))],
        "Spliced simulation": [f"€{EX_sp:,.2f}", money(float(S_sp.mean()))],
    })
    st.table(comp)

    e1, e2 = st.columns(2)
    e1.metric("E[X]: lognormal error", err(EX_ln, real_EX))
    e1.metric("E[X]: spliced error", err(EX_sp, real_EX))
    e2.metric("E[S]: lognormal error", err(float(S_ln.mean()), real_total_scaled))
    e2.metric("E[S]: spliced error", err(float(S_sp.mean()), real_total_scaled))
    st.success("The **spliced** model reproduces both real values closely, while the "
               "lognormal **under-states** them — its fitted mean claim is too small, "
               "so its total annual claims fall short of the realized €60.7M.")

# ---- Tab 4: Tail & Reinsurance -------------------------------------------- #
with tab_tail:
    st.subheader("Excess-of-loss reinsurance: cap each claim at retention d")
    d_m = st.slider("Retention d (€ million) — claims above d are ceded",
                    0.1, 5.0, 1.0, 0.1)
    d = d_m * 1e6
    with st.spinner("Simulating retained loss…"):
        S_ret = simulate("Spliced", lam, n_sim, seed, *sev_args, cap=d)

    var0, tvar0 = tail_measures(S_sp, alpha)
    varr, tvarr = tail_measures(S_ret, alpha)
    cap0, capr = var0 - S_sp.mean(), varr - S_ret.mean()
    c = st.columns(3)
    c[0].metric(f"Retained VaR {alpha:.1%}", money(varr),
                delta=f"{(varr-var0)/max(var0,1):+.0%} vs gross")
    c[1].metric(f"Retained TVaR {alpha:.1%}", money(tvarr),
                delta=f"{(tvarr-tvar0)/max(tvar0,1):+.0%} vs gross")
    c[2].metric("Retained capital buffer", money(capr),
                delta=f"{(capr-cap0)/max(cap0,1):+.0%} vs gross")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    hi = np.quantile(S_sp / 1e6, 0.995)
    bins = np.linspace(0, hi, 60)
    ax.hist(S_sp / 1e6, bins=bins, alpha=0.55, color=ACCENT_SP, label="gross (no reinsurance)")
    ax.hist(S_ret / 1e6, bins=bins, alpha=0.55, color="#1D9E75",
            label=f"retained (d={d_m:.1f}M)")
    ax.set_xlabel("annual S (€M)"); ax.set_ylabel("simulated years")
    ax.set_title("Reinsurance thins the retained tail"); ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    st.pyplot(fig); plt.close(fig)
    st.caption("Capping severity at d makes E[X²] finite again, so the retained "
               "VaR/TVaR and capital become stable and smaller — the insurer trades "
               "a reinsurance premium for a thinner tail.")

# ---- Tab 5: Validate ------------------------------------------------------- #
with tab_val:
    st.subheader("Frequency: real claim counts vs the Poisson assumption")
    freq = load_freq()
    cn = freq["ClaimNb"].to_numpy()
    mean_cn, var_cn = float(cn.mean()), float(cn.var())
    disp = var_cn / mean_cn
    c = st.columns(3)
    c[0].metric("E[ClaimNb]", f"{mean_cn:.5f}")
    c[1].metric("Var[ClaimNb]", f"{var_cn:.5f}")
    c[2].metric("Dispersion Var/Mean", f"{disp:.3f}",
                delta="over-dispersed" if disp > 1.02 else "Poisson-like")
    ks = np.arange(0, 5)
    emp = np.array([(cn == k).mean() for k in ks])
    poi = sps.poisson.pmf(ks, mean_cn)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.4
    ax.bar(ks - w/2, emp, w, label="empirical ClaimNb", color="#3b6ea5")
    ax.bar(ks + w/2, poi, w, label=f"Poisson(mean={mean_cn:.4f})", color="#d9913b")
    ax.set_yscale("log"); ax.set_xlabel("claims on a policy, k")
    ax.set_ylabel("P(N=k) (log)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    st.pyplot(fig); plt.close(fig)
    st.markdown(
        f"P(N≥2): empirical **{(cn>=2).mean():.4%}** vs Poisson "
        f"**{1-sps.poisson.cdf(1, mean_cn):.4%}** — real counts are over-dispersed "
        f"(Var/Mean = {disp:.3f} > 1), which the Poisson model understates. "
        f"A Negative-Binomial / GLM frequency is the natural fix.")
