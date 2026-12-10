"""Prediction-PDF enhancement: plots + tables derived from the Dec 2026 pipeline run.

Reads only committed pipeline outputs in tables//figures/ (no refit, no new
parameters) and writes prediction-specific exhibits:
  figures/pred_*.png + .pdf  (Okabe-Ito, DejaVu Sans, 300 DPI)
  tables/pred_*.csv/.tex/.xlsx (+ pred_tables_index.csv registry)

Run: python3 build_prediction_enhancement.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox as _Bbox, ScaledTranslation as _ST

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables")
FIGS = os.path.join(ROOT, "figures")

import contextlib as _cl, io as _io
with _cl.redirect_stdout(_io.StringIO()), _cl.redirect_stderr(_io.StringIO()):
    from ai_ecosystem_model import apply_glossy_figure_style as _GLOSS_FN

# Single house style for every pred_* exhibit (set AFTER importing ai_ecosystem_model
# so compact 7x3.6 figures keep 10pt titles and 9pt axis labels):
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.labelweight": "bold",
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.title_fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "figure.dpi": 300, "savefig.dpi": 300,
    "figure.titlesize": 10.5, "figure.titleweight": "bold",
})
FOOT_SIZE = 6
# High-contrast jewel-tone palette (colorblind-safe Okabe-Ito hue family)
OI = ["#0057B8", "#D9480F", "#047857", "#AD1457", "#0284C7", "#D97706", "#0F172A"]
ARCH = ["Hardware", "Cloud Providers", "Foundation Models", "LLM Wrappers"]
ARCH_C = {"Hardware": OI[0], "Cloud Providers": OI[1],
          "Foundation Models": OI[2], "LLM Wrappers": OI[3]}

FOOT = ""

def savefig(fig, stem):
    _GLOSS_FN(fig)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGS, stem + "." + ext),
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote figures/{stem}.png/.pdf")

def save_table(df, stem):
    df.to_csv(os.path.join(TABLES, stem + ".csv"), index=False)
    import contextlib as _cl, io as _io
    with _cl.redirect_stdout(_io.StringIO()), _cl.redirect_stderr(_io.StringIO()):
        from ai_ecosystem_model import TableGenerator as _TG
    with open(os.path.join(TABLES, stem + ".tex"), "w", encoding="utf-8") as f:
        f.write(_TG._table_latex(df, stem.replace("_", " "), stem))
    try:
        df.to_excel(os.path.join(TABLES, stem + ".xlsx"), index=False)
    except Exception as e:
        print(f"  xlsx skipped for {stem}: {e}")
    print(f"  wrote tables/{stem}.csv/.tex/.xlsx")

def _assert_no_overlap(fig, texts, stem):
    """Fail loudly if any two annotation bboxes intersect (rendered)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in texts]
    bad = [(a, b) for a in range(len(boxes)) for b in range(a + 1, len(boxes))
           if boxes[a].overlaps(boxes[b])]
    assert not bad, f"{stem}: {len(bad)} overlapping text pairs: {bad}"

# Quarter labels for prediction-block horizons.
def q_label(nq, vintage_y=2026, vintage_q=4):
    """Quarters elapsed from a run vintage as Qn'yy (e.g. 10.0 -> Q2'29)."""
    q = (vintage_q - 1) + int(round(float(nq)))
    return f"Q{q % 4 + 1}'{(vintage_y + q // 4) % 100:02d}"


# ---- Price gauges: convexity + crash hazard (GitHub-surveyed, scipy only) ----
# Two cheap, transparent price lenses triangulated against the formation and
# burst clocks. (a) Convexity: OLS log-price ~ t + t^2 per trailing window;
# the t-stat of the quadratic term reads super-exponential (bubble-like)
# acceleration without LPPL's fragile log-periodic fit (evaluated and
# rejected on this data: degenerate optima, no tc convergence). (b) Hazard:
# logistic map of standardized drawdown depth/duration, distance from the
# 52w high, and 13w realized vol, times a trailing-vol-tercile regime
# multiplier -- the regime-aware-hazard pattern, with stated (not fitted)
# weights, so the crash-capture backtest below is descriptive, not overfit.
CONVEX_WINDOWS = [26, 52, 78]
CONVEX_FIRE_T = 2.0
# Three orthogonal price features (dd = 52w drawdown, dur = weeks below high, vol = 13w vol).
# Prior 'dist' was identically equal to 'dd' (r = 1.00) and double-weighted drawdown; removed.
HAZ_WEIGHTS = {"dd": 1.0, "dur": 0.6, "vol": 0.9}
HAZ_REGIME_MULT = {"High": 1.2, "Mid": 1.0, "Low": 0.85}
# Standardization floors: near-degenerate histories (a straight-up year)
# must not manufacture hazard out of microscopic dips.
HAZ_SD_FLOORS = {"dd": 2.0, "dur": 4.0, "vol": 2.0}


def convex_tstat(y):
    """One-sided t-stat of the quadratic term in log-price ~ t + t^2."""
    y = np.asarray(y, dtype=float)
    L = len(y)
    if L <= 3 or not np.all(np.isfinite(y)):
        return 0.0
    if float(np.var(y)) == 0.0:
        return 0.0  # constant history: no curvature to measure, not a fire
    # Center and scale t so X^T X is well-conditioned (t-stat of t^2 is affine-invariant).
    t = np.arange(L, dtype=float)
    tc = (t - t.mean()) / max(float(t.std()), 1e-12)
    X = np.column_stack([np.ones(L), tc, tc ** 2])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = L - 3
    s2 = float(resid @ resid) / dof
    if s2 <= 1e-18:
        if beta[2] > 1e-12:
            return float(np.inf)
        if beta[2] < -1e-12:
            return float(-np.inf)
        return 0.0
    cov22 = float(np.linalg.pinv(X.T @ X)[2, 2])
    se = float(np.sqrt(max(s2 * cov22, 0.0)))
    return float(beta[2] / se) if se > 0 else 0.0


def price_features(px):
    """Weekly factor frame: 52w drawdown depth, duration below 52w high, 13w vol.

    Pre-warmup weeks stay NaN so rolling z-score statistics are not biased by
    artificial zeros.
    """
    px = np.asarray(px, dtype=float)
    n = len(px)
    s = pd.Series(px)
    hi52 = s.rolling(52, min_periods=52).max().to_numpy()
    dd = np.where(np.isfinite(hi52) & (hi52 > 0), (hi52 - px) / hi52 * 100.0, np.nan)
    runmax = s.rolling(52, min_periods=1).max().to_numpy()
    is_high = (px >= runmax - 1e-12)
    dur = np.zeros(n, dtype=float)
    for i in range(1, n):
        dur[i] = 0.0 if is_high[i] else dur[i - 1] + 1.0
    lr = np.zeros(n, dtype=float)
    lr[1:] = np.diff(np.log(np.maximum(px, 1e-12)))
    vol = pd.Series(lr).rolling(13, min_periods=13).std().to_numpy() * np.sqrt(52) * 100.0
    return pd.DataFrame({"dd": dd, "dur": dur, "vol": vol})


def hazard_frame(feats):
    """Hazard 0-100, regime, and top factor per week (vectorized, causal)."""
    cols = list(HAZ_WEIGHTS.keys())
    fsub = feats[cols]
    mu = fsub.rolling(260, min_periods=52).mean().shift(1)
    sd = fsub.rolling(260, min_periods=52).std().shift(1)
    floors = pd.Series(HAZ_SD_FLOORS).reindex(cols).to_numpy()
    sd_arr = np.where(np.isfinite(sd.to_numpy()), np.maximum(sd.to_numpy(), floors), np.nan)
    sd = pd.DataFrame(sd_arr, index=sd.index, columns=cols)
    z = (fsub - mu) / sd
    lin = sum(HAZ_WEIGHTS[k] * z[k] for k in cols)
    base = 100.0 / (1.0 + np.exp(-lin))
    qlo = fsub["vol"].rolling(260, min_periods=52).quantile(1 / 3).shift(1)
    qhi = fsub["vol"].rolling(260, min_periods=52).quantile(2 / 3).shift(1)
    regime = pd.Series(np.where(fsub["vol"] >= qhi, "High",
                                np.where(fsub["vol"] <= qlo, "Low", "Mid")),
                       index=fsub.index)
    mult = regime.map(HAZ_REGIME_MULT)
    score = (base * mult).clip(0.0, 100.0)
    contrib = pd.DataFrame({k: HAZ_WEIGHTS[k] * z[k] for k in cols})
    has_any = contrib.notna().any(axis=1)
    top = contrib.fillna(-np.inf).idxmax(axis=1).where(has_any, "n/a")
    return score, regime, top, z


# ---- ML horse-race (RSI evaluation): L2 logistic crash model vs stated weights ----
ML_FEATS = ["dd", "dur", "vol"]
ML_C = 1.0  # stated regularization strength, in the stated-not-fitted convention
ML_CUTOFFS = {"wf": "2007-01-01", "late": "2016-01-01"}


def standardize_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def fit_crash_logit(Ztr, ytr, C=ML_C):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=5000)
    clf.fit(Ztr, ytr)
    return clf


def era_scores(y, scores, era, q=0.80):
    """Capture share + AUC of scores over era crash weeks (NaN & single-class safe)."""
    from sklearn.metrics import roc_auc_score
    m = era & (y == 1) & np.isfinite(scores)
    ref = era & np.isfinite(scores)
    n = int(m.sum())
    n_ref = int(ref.sum())
    if n == 0 or n_ref == 0:
        return {"n_crash": 0, "capture": float("nan"),
                "lift": float("nan"), "auc": float("nan")}
    thr = float(np.quantile(scores[ref], q))
    cap = float((scores[m] >= thr).mean())
    auc = float(roc_auc_score(y[ref], scores[ref])) if (0 < n < n_ref) else float("nan")
    return {"n_crash": n, "capture": cap, "lift": cap / (1 - q), "auc": auc}


def crash_capture(px, scores, thresh=0.20):
    """Share of >=20%-drawdown weeks scoring in the top quintile (lift vs 0.20)."""
    px = np.asarray(px, dtype=float)
    peak = np.maximum.accumulate(px)
    dd = np.where(peak > 0, (peak - px) / peak, 0.0)
    ok = np.isfinite(scores.to_numpy())
    crash = (dd >= thresh) & ok
    if not crash.any() or not ok.any():
        return {"capture": 0.0, "lift": 0.0, "threshold": float("nan"),
                "crash_weeks": 0, "weeks": int(ok.sum())}
    thr = float(np.quantile(scores.to_numpy()[ok], 0.80))
    cap = float((scores.to_numpy()[crash] >= thr).mean())
    return {"capture": cap, "lift": cap / 0.20, "threshold": thr,
            "crash_weeks": int(crash.sum()), "weeks": int(ok.sum())}

def main():
    form = pd.read_csv(os.path.join(TABLES, "table_7.10_bubble_formation.csv"))
    burst = pd.read_csv(os.path.join(TABLES, "table_7.11_burst_ranking.csv"))
    gdp = pd.read_csv(os.path.join(TABLES, "table_7.12_gdp_impact.csv"))
    deb = pd.read_csv(os.path.join(TABLES, "table_7.14_debtrank_contagion.csv"))
    cred = pd.read_csv(os.path.join(TABLES, "table_7.15_credit_monitor.csv"))
    geo = pd.read_csv(os.path.join(TABLES, "table_7.19_geography_overlay.csv"))
    val = pd.read_csv(os.path.join(TABLES, "enhanced_valuation_metrics.csv"))
    synergy = pd.read_csv(os.path.join(TABLES, "table_7.6_policy_synergy.csv"))
    stab = pd.read_csv(os.path.join(TABLES, "table_7.4_stability_screen.csv"))
    a3 = pd.read_csv(os.path.join(TABLES, "table_A.3.success.scores.csv"))
    salt_p = os.path.join(TABLES, "table_8.4.csv")
    salt_df = pd.read_csv(salt_p) if os.path.exists(salt_p) else pd.DataFrame()
    os.makedirs(FIGS, exist_ok=True)

    f2 = form.sort_values("Formation_Prob_Pct", ascending=False).reset_index(drop=True)
    order = list(f2["Archetype"])

    # ---- F1: formation scores with robustness bands ----
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(order))
    vals = f2["Formation_Prob_Pct"].values
    lo = vals - f2["Prob_Low_Pct"].values
    hi = f2["Prob_High_Pct"].values - vals
    ax.bar(x, vals, yerr=[lo, hi], capsize=4, color=[ARCH_C[a] for a in order],
           edgecolor="black", linewidth=0.6, error_kw={"ecolor": "black", "lw": 1.2})
    for i, v in enumerate(vals):
        ax.text(i, v + hi[i] + 1.2, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x, order, rotation=0, ha="center")
    ax.set_ylabel("Bubble-condition score (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Archetype Bubble-Vulnerability Scores with Robustness Bands")
    fig.tight_layout()
    savefig(fig, "pred_formation_bands")

    # ---- F2: burst losses mild vs severe ----
    b2 = burst.sort_values("Total_Loss_Severe_$B", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(b2))
    ax.bar(x - 0.2, b2["Total_Loss_Severe_$B"], 0.4, label="Severe (70% impair)",
           color=[ARCH_C[a] for a in b2["Archetype"]], edgecolor="black", linewidth=0.6)
    ax.bar(x + 0.2, b2["Total_Loss_Mild_$B"], 0.4, label="Mild (30% impair)",
           color=[ARCH_C[a] for a in b2["Archetype"]], edgecolor="black",
           linewidth=0.6, alpha=0.35, hatch="//")
    for i, v in enumerate(b2["Total_Loss_Severe_$B"]):
        ax.text(i - 0.2, v + 3, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
    for i, v in enumerate(b2["Total_Loss_Mild_$B"]):
        ax.text(i + 0.2, v + 1.5, f"{v:.1f}", ha="center", fontsize=7,
                color="0.25")
    ax.set_xticks(x, b2["Archetype"], rotation=0, ha="center")
    ax.set_ylabel("Total loss ($B)")
    ax.set_title("First-Round Burst Losses by Archetype: Severe vs. Mild Regimes")
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    savefig(fig, "pred_burst_waterfall")

    # ---- F3: GDP transmission stacked ----
    def ch(df, s):
        c = float(df[(df["Channel"] == "AI capex cut") & (df["Severity"] == s)]["GDP_Loss_$B"].iloc[0])
        w = float(df[(df["Channel"] == "Equity wealth effect") & (df["Severity"] == s)]["GDP_Loss_$B"].iloc[0])
        tot = float(df[(df["Channel"] == "Combined") & (df["Severity"] == s)]["GDP_Loss_$B"].iloc[0])
        pct = float(df[(df["Channel"] == "Combined") & (df["Severity"] == s)]["GDP_Share_Pct"].iloc[0])
        return c, w, tot, pct
    mc, mw, mtot, mpct = ch(gdp, "mild")
    sc, sw, stot, spct = ch(gdp, "severe")
    gdp_xlabs = [f"Mild\n${mtot:.1f}B ({mpct:.3f}%)", f"Severe\n${stot:.1f}B ({spct:.3f}%)"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(gdp_xlabs, [mc, sc], 0.55,
           label="Canceled capex", color=OI[0], edgecolor="black")
    ax.bar(gdp_xlabs, [mw, sw], 0.55,
           bottom=[mc, sc], label="Wealth effect (4c/$)", color=OI[5], edgecolor="black")
    for i, (_, c, w) in enumerate((("mild", mc, mw), ("severe", sc, sw))):
        ax.text(i, c / 2, f"${c:.0f}B", ha="center", fontsize=9,
                fontweight="bold", color="white")
        ax.text(i, c + w / 2, f"${w:.1f}B", ha="center", fontsize=8,
                fontweight="bold", color="white")
    ax.set_ylabel("GDP cost ($B)")
    ax.set_title("U.S. Macroeconomic Transmission by Channel and Severity")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "pred_gdp_waterfall")

    # ---- F4: contractual schedule & loss-regime reversal + switching frontier ----
    _deps_live = pd.read_csv(os.path.join(TABLES, "industry_dependencies_enhanced.csv"))
    if "Booking_Status" in _deps_live.columns:
        _deps_live = _deps_live[_deps_live["Booking_Status"].fillna("").astype(str).str.lower() == "committed"]
    _base_frame = round(float(pd.to_numeric(_deps_live["Dependency_Value_Billions"], errors="coerce").fillna(0.0).sum()), 2)
    _eff_frame = round(float(pd.to_numeric(_deps_live.get("Effective_Cutoff_Billions", _deps_live["Dependency_Value_Billions"]), errors="coerce").fillna(0.0).sum()), 2)
    _act_frame = round(_base_frame + 60.0, 1)
    mild_total_loss = float(burst["Total_Loss_Mild_$B"].sum())
    sev_total_loss = float(burst["Total_Loss_Severe_$B"].sum())

    import contextlib
    import io
    import ai_ecosystem_model as M
    _data_live = M.load_all_data()
    _hhi_sh = M.within_layer_hhi_map(normalized=True)
    _bb_live = M.BubbleBurstAnalyzer(
        _data_live["players"], M.CircularDealsAnalyzer(_data_live["dependencies"]),
        dependencies_df=_data_live["dependencies"], hhi_shares=_hhi_sh, output_dir=TABLES)
    _gf_live = M.GameTheoryFramework(_data_live["players"])
    with contextlib.redirect_stdout(io.StringIO()):
        _gf_live.construct_payoff_matrices()
        _gf_live.find_nash_equilibria()
    _jc_live = M.StructuralEstimationAnalyzer(_gf_live, _bb_live, output_dir=TABLES).joint_order_check(n_draws=300, seed=7)
    _reg_p = os.path.join(TABLES, "table_7.11b_ledger_regime_sensitivity.csv")
    _reg_df = pd.read_csv(_reg_p) if os.path.exists(_reg_p) else _bb_live.ledger_regime_sensitivity()
    _thresh = _bb_live.hardware_displacement_threshold()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.4, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]})
    _rsub = _reg_df.iloc[:5].copy()
    _rlabs = ["Current-Eff.\n($425.4B)", "Full Signed\n($563.2B)", "Excl. $110B\nAWS-Anth.", "Excl. $105B\nNVDA Guar.", "+M02 $390B\n10-Q Supply"]
    _rx = np.arange(len(_rsub))
    _w = 0.25
    ax_l.bar(_rx - _w, _rsub["HW_Severe_$B"], _w, label="Hardware", color=ARCH_C["Hardware"], edgecolor="black")
    ax_l.bar(_rx, _rsub["Cloud_Severe_$B"], _w, label="Cloud Providers", color=ARCH_C["Cloud Providers"], edgecolor="black")
    ax_l.bar(_rx + _w, _rsub["FM_Severe_$B"], _w, label="Foundation Models", color=ARCH_C["Foundation Models"], edgecolor="black")
    for idx_r, row_r in _rsub.reset_index(drop=True).iterrows():
        top_v = max(float(row_r["HW_Severe_$B"]), float(row_r["Cloud_Severe_$B"]), float(row_r["FM_Severe_$B"]))
        win_tag = "HW #1" if str(row_r["Rank_1"]) == "Hardware" else "Cloud #1"
        ax_l.text(idx_r, top_v + 4.0, win_tag, ha="center", fontsize=7.2, fontweight="bold")
    ax_l.set_xticks(_rx, _rlabs, fontsize=7.0)
    ax_l.set_ylim(0, max(float(_rsub["HW_Severe_$B"].max()), float(_rsub["Cloud_Severe_$B"].max())) * 1.24)
    ax_l.set_ylabel("Severe burst loss ($B)")
    ax_l.set_title("(a) Loss Incidence Across Contractual Regimes", fontsize=9.5)
    ax_l.legend(fontsize=7, loc="upper left", frameon=True)

    _m_grid = np.linspace(0.0, 200.0, 25)
    _hw_curve, _cl_curve, _fm_curve = [], [], []
    _raw_deps = M.EmbeddedDataSource.get_industry_dependencies()
    _m02_m = _raw_deps["Contract_ID"].astype(str).str.strip() == "M02"
    for _mv in _m_grid:
        _dm = _raw_deps.copy()
        if float(_mv) > 0.0:
            _dm.loc[_m02_m, "Booking_Status"] = "committed"
            _dm.loc[_m02_m, "Dependency_Value_Billions"] = float(_mv)
        _cam = M.CircularDealsAnalyzer(_dm, value_col="Dependency_Value_Billions")
        _bbm = M.BubbleBurstAnalyzer(
            _data_live["players"], _cam, dependencies_df=_dm,
            hhi_shares=_hhi_sh, output_dir=TABLES, value_col="Dependency_Value_Billions")
        _rkm = _bbm.burst_impact().set_index("Archetype")
        _hw_curve.append(float(_rkm.loc["Hardware", "Total_Loss_Severe_$B"]))
        _cl_curve.append(float(_rkm.loc["Cloud Providers", "Total_Loss_Severe_$B"]))
        _fm_curve.append(float(_rkm.loc["Foundation Models", "Total_Loss_Severe_$B"]))
    ax_r.plot(_m_grid, _hw_curve, color=ARCH_C["Hardware"], lw=2.2, label="Hardware severe loss")
    ax_r.plot(_m_grid, _cl_curve, color=ARCH_C["Cloud Providers"], lw=2.2, ls="--", label="Cloud severe loss")
    ax_r.plot(_m_grid, _fm_curve, color=ARCH_C["Foundation Models"], lw=1.6, ls="-.", label="FM severe loss")
    _ms = float(_thresh["m02_rank1_threshold_b"])
    _mtie = float(_thresh["tie_loss_b"])
    _c01_r2 = float(_thresh["c01_rank2_threshold_b"])
    _c01_pct = float(_thresh["c01_rank2_share_pct"])
    ax_r.axvline(_ms, color="#DC2626", ls=":", lw=1.4)
    ax_r.scatter([_ms], [_mtie], color="#DC2626", s=45, zorder=5)
    ax_r.annotate(f"HW #1 crossover:\n${_ms:.1f}B M02 ({_thresh['m02_rank1_share_pct']:.1f}%)\n[C01 #2: ${_c01_r2:.1f}B / {_c01_pct:.1f}%]",
                  xy=(_ms, _mtie), xytext=(_ms + 18.0, _mtie - 36.0),
                  fontsize=7.0, fontweight="bold", color="#991B1B",
                  bbox=dict(facecolor="white", edgecolor="#FCA5A5", boxstyle="round,pad=0.25", alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0))
    ax_r.set_xlabel("Active M02 upstream supply commitment ($B on $563.2B base)")
    ax_r.set_ylabel("Severe loss ($B)")
    ax_r.set_ylim(45, max(max(_hw_curve), max(_cl_curve)) * 1.15)
    ax_r.set_title("(b) Upstream Rank-1 Crossover Frontier", fontsize=9.5)
    ax_r.legend(fontsize=6.8, loc="upper left", frameon=True)
    fig.tight_layout()
    savefig(fig, "pred_scenario_ladder")

    # ---- F5: valuation scatter P/E vs circular dependency ----
    v = val.copy()
    v["pe"] = pd.to_numeric(v["pe_ratio"], errors="coerce")
    v["dep"] = pd.to_numeric(v["circular_revenue_dependency"], errors="coerce")
    v = v[np.isfinite(v["pe"]) & np.isfinite(v["dep"]) & (v["pe"] > 0) & (v["pe"] < 1000)]
    flag_c = {"Positive": OI[2], "Negative": OI[1], "Neutral": "0.55"}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for fl, sub in v.groupby("screen_flag"):
        ax.scatter(sub["dep"], sub["pe"], s=np.sqrt(sub["market_cap"]) * 4,
                   c=flag_c.get(fl, "0.55"), label=fl, alpha=0.8, edgecolors="black", linewidths=0.5)
    ax.set_xlabel("Circular-revenue dependency (revenue share)")
    ax.set_ylabel("Trailing P/E (log scale)")
    ax.set_yscale("log")
    ax.axhline(35, color="red", ls="--", lw=1, alpha=0.7)
    _x0, _x1 = ax.get_xlim()
    _high_thr = 0.50 if v["dep"].max() <= 1.2 else 1.5
    ax.axvspan(_high_thr, max(_x1, _high_thr + 0.1), color="red", alpha=0.06, zorder=0)
    zone = ax.text(v["dep"].max(), 37, "stretched multiple zone", fontsize=7,
                   color="red", ha="right", va="bottom",
                   bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_title("Trailing P/E Multiples vs. Circular-Revenue Dependency")
    ax.legend(title="Screen", fontsize=8)
    candidates = [(7, 7), (7, -15), (-12, 7), (-12, -15), (16, -2),
                  (-42, -2), (7, 14), (-12, -22), (22, 10), (-52, 10),
                  (-72, -30), (30, -28), (-72, 18), (34, 22), (-20, 28),
                  (-20, -36), (50, -14), (-72, -8), (48, 16), (-30, 30)]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied = [zone.get_window_extent(renderer)]
    _pad = 4  # pt margin inside the axes for label boxes
    inset = _Bbox([[ax.bbox.x0 + _pad, ax.bbox.y0 + _pad],
                   [ax.bbox.x1 - _pad, ax.bbox.y1 - _pad]])

    def _fits(box):
        return (inset.contains(box.x0, box.y0)
                and inset.contains(box.x1, box.y1))

    anns, fallback = [], []
    lab = v[(v["pe"] > 60) | (v["dep"] >= _high_thr)].sort_values("market_cap", ascending=False)
    for _, r in lab.iterrows():
        done = False
        for dx, dy in candidates:
            t = ax.text(r["dep"], r["pe"], r["company_name"], fontsize=7,
                        transform=(ax.transData
                                   + _ST(dx / 72., dy / 72.,
                                         fig.dpi_scale_trans)),
                        ha="left", va="bottom",
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=1.0))
            fig.canvas.draw()
            box = t.get_window_extent(fig.canvas.get_renderer())
            if _fits(box) and not any(box.overlaps(o) for o in occupied):
                occupied.append(box)
                anns.append((t, r, dx, dy))
                done = True
                break
            t.remove()
        if not done:
            t = ax.text(r["dep"], r["pe"], r["company_name"], fontsize=7,
                        transform=(ax.transData
                                   + _ST(candidates[0][0] / 72.,
                                         candidates[0][1] / 72.,
                                         fig.dpi_scale_trans)),
                        ha="left", va="bottom",
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=1.0))
            anns.append((t, r, candidates[0][0], candidates[0][1]))
            fallback.append(r["company_name"])
    assert not fallback, f"pred_valuation_scatter: no clean slot for {fallback}"
    _assert_no_overlap(fig, [t for t, _, _, _ in anns],
                       "pred_valuation_scatter")
    for t, r, dx, dy in anns:
        ax.annotate("", xy=(r["dep"], r["pe"]), xytext=(r["dep"], r["pe"]),
                    textcoords=(ax.transData
                                + _ST(dx / 72., dy / 72.,
                                      fig.dpi_scale_trans)),
                    arrowprops=dict(arrowstyle="-", color="0.45", lw=0.6,
                                    shrinkA=1.5, shrinkB=1.5))
    fig.tight_layout()
    savefig(fig, "pred_valuation_scatter")

    # ---- F6: robustness survival (100% live from decisive joint_order_check) ----
    _core_stab_rows = stab[stab["Game"].str.contains("Hardware") & stab["Game"].str.contains("Cloud")]
    core_stab_pct = float(_core_stab_rows["NE_Stability_Pct"].iloc[0]) if not _core_stab_rows.empty else 62.1
    _oat_b_pct = 100.0 * float(_jc_live["oat_burst_matches"]) / max(float(_jc_live["oat_burst_runs"]), 1.0)
    _oat_f_pct = 100.0 * float(_jc_live["oat_formation_matches"]) / max(float(_jc_live["oat_formation_runs"]), 1.0)
    _up_pct = float(_jc_live.get("upstream_first_pct", _jc_live["hw_first_pct"] + _jc_live["cloud_first_pct"]))
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    labels = ["OAT extremes\n(16 runs)", "Joint 4-rank\nexact (300)", "Top-1 thesis\n(Upstream / FM)",
              "Noise*\n(2.5/5/10%)"]
    burst_surv = [_oat_b_pct, float(_jc_live["burst_exact_pct"]), _up_pct, core_stab_pct]
    form_surv = [_oat_f_pct, float(_jc_live["formation_exact_pct"]), float(_jc_live["fm_top_pct"]), core_stab_pct]
    x = np.arange(len(labels))
    bars_b = ax.bar(x - 0.2, burst_surv, 0.38, label="Loss ranking / Upstream #1 (%)", color=OI[0],
                    edgecolor="black")
    bars_b[3].set_hatch("///")
    ax.bar(x + 0.2, form_surv, 0.38, label="Vulnerability ranking / FM #1 (%)", color=OI[5], edgecolor="black")
    ax.set_xticks(x, labels); ax.set_ylabel("Survival / agreement (%)"); ax.set_ylim(0, 115)
    for i, (b_, f_) in enumerate(zip(burst_surv, form_surv)):
        ax.text(i - 0.2, b_ + 1.5, f"{b_:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        ax.text(i + 0.2, f_ + 1.5, f"{f_:.1f}", ha="center", fontsize=7.5)
    ax.set_title("Decisive Parameter-Perturbation Survival: Loss vs. Vulnerability Rankings")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    savefig(fig, "pred_robustness_survival")

    # ---- F7: cascade direct vs second round ----
    d2 = pd.merge(burst[["Archetype", "Direct_Loss_Severe_$B"]],
                  deb[["Archetype", "Second_Round_Loss_$B"]], on="Archetype")
    d2 = d2.sort_values("Direct_Loss_Severe_$B", ascending=True)
    dir_sum = float(d2["Direct_Loss_Severe_$B"].sum())
    r2_sum = float(d2["Second_Round_Loss_$B"].sum())
    dr_mult = (dir_sum + r2_sum) / max(dir_sum, 1e-9)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.barh(d2["Archetype"], d2["Direct_Loss_Severe_$B"], color=[ARCH_C[a] for a in d2["Archetype"]],
            edgecolor="black")
    ax.barh(d2["Archetype"], d2["Second_Round_Loss_$B"], left=d2["Direct_Loss_Severe_$B"],
            color="white", hatch="///", edgecolor="black")
    for _, r in d2.iterrows():
        tot = r["Direct_Loss_Severe_$B"] + r["Second_Round_Loss_$B"]
        ax.text(tot + 2, r["Archetype"], f"${tot:.1f}B", va="center",
                fontsize=8, fontweight="bold")
    from matplotlib.patches import Patch as _Patch4
    ax.legend(handles=[_Patch4(facecolor="0.75", edgecolor="black",
                               label=f"Direct (${dir_sum:.1f}B)"),
                       _Patch4(facecolor="white", edgecolor="black", hatch="///",
                               label=f"Second round (${r2_sum:.1f}B)")],
              fontsize=8, loc="lower right")
    ax.set_xlabel("Severe loss ($B)")
    ax.set_title(f"First-Round Direct vs. DebtRank Second-Round Losses (Multiplier {dr_mult:.3f}x)")
    fig.tight_layout()
    savefig(fig, "pred_cascade_stack")

    # ---- F8: geography portable rule ----
    g2 = geo.sort_values("GDP_Share_Pct", ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.barh(g2["Economy"], g2["GDP_Share_Pct"],
            color=[OI[0] if x == "N" else "#475569" for x in g2["Illustrative"]], edgecolor="#0F172A")
    for i, (_, r) in enumerate(g2.reset_index(drop=True).iterrows()):
        ax.text(r["GDP_Share_Pct"] + 0.012, i, f'{r["GDP_Share_Pct"]:.3f}% (${r["Combined_Loss_$B"]:.1f}B)',
                va="center", fontsize=8, fontweight="bold", color="#0F172A")
        if r["Illustrative"] == "Y":
            ax.text(r["GDP_Share_Pct"] / 2, i, "illustrative", ha="center", va="center",
                    fontsize=7, fontweight="bold", style="italic", color="white")
    ax.set_xlabel("Combined GDP share (%)")
    ax.set_title("Cross-Economy GDP-at-Risk Under the Portable Transmission Rule")
    from matplotlib.patches import Patch as _Patch3
    ax.legend(handles=[_Patch3(facecolor=OI[0], edgecolor="#0F172A",
                               label="US (calibrated)"),
                       _Patch3(facecolor="#475569", edgecolor="#0F172A",
                               label="Illustrative scenario")],
              frameon=True, fontsize=8, loc="center left",
              bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    savefig(fig, "pred_geography_bars")

    # ---- F9: booked-frame layer composition (Table A.4) ----
    lay = pd.read_csv(os.path.join(TABLES, "table_A.4.layer.exposure.csv"))
    _is_memo = lay["Exposure_Treatment"].fillna("").str.contains("MEMO")
    committed = lay[~lay["Layer"].fillna("").str.startswith("TOTAL") & (~_is_memo)].copy()
    memo = lay[_is_memo].copy()
    committed["Value_$B"] = pd.to_numeric(committed["Value_$B"], errors="coerce")
    committed["Share"] = pd.to_numeric(committed["Share_of_Committed_Pct"], errors="coerce")
    memo["Value_$B"] = pd.to_numeric(memo["Value_$B"], errors="coerce")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.6),
                                  gridspec_kw={"width_ratios": [1.8, 2.2]})
    cc = [OI[0], OI[1], OI[5]]
    bars = ax.bar(committed["Layer"].str.replace("-procurement", "\nproc.")
                  .str.replace("-equity", "\n eq.").str.replace("-guarantee", "\n guar."),
                  committed["Value_$B"], color=cc[:len(committed)], edgecolor="black")
    for b, v, s in zip(bars, committed["Value_$B"], committed["Share"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 8, f"${v:.0f}B\n({s:.1f}%)",
                ha="center", fontsize=8, fontweight="bold")
    ax.set_ylim(0, max(float(committed["Value_$B"].max()) * 1.28, 480.0))
    ax.set_ylabel("Committed value ($B)")
    ax.set_title("(a) Audited Committed Ledger ($563.2B)", fontsize=9.5)
    _short_memo = {
        "recognized-revenue-memo": "Past sales\nrun-rate",
        "upstream-purchase-obligation": "Upstream\n10-Q supply",
        "prospective-capacity": "Prosp.\nMOUs",
        "vertical-integration": "M&A\ncontrol",
        "api-flow-proxy": "API flow\nproxy",
    }
    memo_labels = [_short_memo.get(str(lbl), str(lbl).replace("-", "\n")) for lbl in memo["Layer"]]
    ax2.bar(memo_labels, memo["Value_$B"],
            color="0.82", edgecolor="black", hatch="///")
    ax2.tick_params(axis="x", labelsize=7.2)
    for i, v in enumerate(memo["Value_$B"]):
        ax2.text(i, v + 14, f"${v:.0f}B" if v >= 10 else f"${v:.1f}B",
                 ha="center", fontsize=7.5, style="italic")
    ax2.set_title("(b) Excluded Memo Items (0% in Committed Total)", fontsize=9.5)
    ax2.set_ylabel("Tracked value ($B)")
    ax2.set_ylim(0, max(float(memo["Value_$B"].max()) * 1.2, 100.0))
    fig.suptitle("Circular Capital Accounting Perimeter: Committed vs. Excluded Exposures",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "pred_layer_composition")

    # ---- F10: bubble-mitigation BCRs (Table 7.13, burst-denominated) ----
    pol = pd.read_csv(os.path.join(TABLES, "table_7.13_bubble_policy.csv"))
    pol = pol[~pol["Intervention"].str.startswith("Combined")].copy()
    short = ["Disclosure &\nmargin rules", "GPU-lending\ncaps", "Compute reserve\nbackstop"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    base = pol["Net_Benefit_$B_Base"].values
    lo = np.maximum(base - pol["Net_Benefit_$B_Conservative"].values, 0.0)
    hi = np.maximum(pol["Net_Benefit_$B_Optimistic"].values - base, 0.0)
    bars = ax.bar(short[:len(pol)], base, yerr=[lo, hi], capsize=5, color=[OI[2], OI[0], OI[5]][:len(pol)],
                  edgecolor="black", error_kw={"ecolor": "black", "lw": 1.2})
    top_y = float(np.max(base + hi))
    ax.set_ylim(0, max(top_y * 1.38, 80.0))
    anns = []
    for b, v, r, h in zip(bars, base, pol["BCR_Base"].values, hi):
        anns.append(ax.text(b.get_x() + b.get_width() / 2, v + h + max(top_y * 0.04, 2.0),
                            f"${v:.1f}B\nBCR {r:.1f}", ha="center", va="bottom",
                            fontsize=8, fontweight="bold",
                            bbox=dict(facecolor="white", edgecolor="none",
                                      pad=1.5)))
    _assert_no_overlap(fig, anns, "pred_bubble_policy_bcr")
    fig.canvas.draw()
    ab = ax.bbox
    for t in anns:
        bb = t.get_window_extent(fig.canvas.get_renderer())
        assert ab.contains(bb.x0, bb.y0) and ab.contains(bb.x1, bb.y1), \
            "pred_bubble_policy_bcr: label escapes axes"
    best_net = float(pol["Net_Benefit_$B_Base"].max())
    best_bcr = float(pol["BCR_Base"].max())
    ax.set_ylabel("Net benefit, base case ($B; whiskers = cons./opt.)")
    ax.set_title(f"Burst-Mitigation Remedies: Net Benefit (Peak \\${best_net:.1f}B) and BCR (Peak {best_bcr:.1f}x)")
    fig.tight_layout()
    savefig(fig, "pred_bubble_policy_bcr")

    # ---- F11: equity impact vs revenue impact (Table 7.11) ----
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    # Explicit non-colliding label offsets per archetype so nearby Cloud/Wrappers stay clear.
    _f11_pos = {
        "Foundation Models": ((-10, -14), "right", "top"),
        "Hardware": ((12, 10), "left", "bottom"),
        "Cloud Providers": ((10, -14), "left", "top"),
        "LLM Wrappers": ((8, 14), "left", "bottom"),
    }
    anns = []
    for _, r in burst.iterrows():
        ax.scatter(r["Revenue_Impact_Severe_Pct"], r["Equity_Impact_Severe_Pct"],
                   s=r["Total_Loss_Severe_$B"] * 2.2, c=ARCH_C[r["Archetype"]],
                   alpha=0.8, edgecolors="black", linewidths=0.7)
        off, ha, va = _f11_pos.get(r["Archetype"], ((6, 6), "left", "bottom"))
        anns.append(ax.annotate(f'{r["Archetype"]}\n(${r["Total_Loss_Severe_$B"]:.0f}B)',
                    (r["Revenue_Impact_Severe_Pct"], r["Equity_Impact_Severe_Pct"]),
                    fontsize=7, xytext=off, textcoords="offset points",
                    va=va, ha=ha))
    ax.margins(x=0.18, y=0.22)
    _assert_no_overlap(fig, anns, "pred_equity_revenue_impact")
    fig.canvas.draw()
    ab = ax.bbox
    for t in anns:
        bb = t.get_window_extent(fig.canvas.get_renderer())
        assert ab.contains(bb.x0, bb.y0) and ab.contains(bb.x1, bb.y1), \
            "pred_equity_revenue_impact: label escapes axes"
    ax.set_xlabel("Revenue contraction, severe (%)")
    ax.set_ylabel("Equity-value impairment, severe (%)")
    ax.set_title("Severe Revenue Contraction vs. Equity-Value Impairment by Archetype", pad=10)
    fig.tight_layout()
    savefig(fig, "pred_equity_revenue_impact")

    # ---- F12: open-weights formation scenario (validated S-LOGIT-w_open channel) ----
    margins = {"Hardware": 0.05, "Cloud Providers": 0.10,
               "Foundation Models": 0.90, "LLM Wrappers": 0.45}
    sig = lambda t: 1.0 / (1.0 + np.exp(-t))
    ow_rows = []
    for _, r in form.iterrows():
        a = r["Archetype"]
        z = float(r["Z_Score"]) + 0.6 * margins[a]
        ow_rows.append({"Archetype": a,
                        "Base": float(r["Formation_Prob_Pct"]),
                        "OW": round(sig(z) * 100, 1),
                        "OW_Lo": round(sig(z - 0.4) * 100, 1),
                        "OW_Hi": round(sig(z + 0.4) * 100, 1)})
    ow = pd.DataFrame(ow_rows)
    assert (ow["OW"] >= ow["Base"]).all(), "Open-weights must non-decrease formation scores"
    assert float(ow.set_index("Archetype").loc["Foundation Models", "OW"]) > float(
        ow.set_index("Archetype").loc["Foundation Models", "Base"])
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(ow))
    b1 = ax.bar(x - 0.2, ow["Base"], 0.4, label="Base", color="0.65", edgecolor="black")
    b2 = ax.bar(x + 0.2, ow["OW"], 0.4, label="Open-weights scenario (archetype colors)",
                color=[ARCH_C[a] for a in ow["Archetype"]], edgecolor="black")
    for i, (_, r) in enumerate(ow.iterrows()):
        d = r["OW"] - r["Base"]
        ax.text(i + 0.2, r["OW"] + 1.5, f'{r["OW"]:.1f} (+{d:.1f})',
                ha="center", fontsize=8, fontweight="bold")
        ax.text(i - 0.2, r["Base"] + 1.5, f'{r["Base"]:.1f}', ha="center", fontsize=8)
    ax.set_xticks(x, ow["Archetype"], rotation=0, ha="center")
    ax.set_ylabel("Bubble-condition score (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Open-Weights Margin-Compression Stress Test on Vulnerability Scores")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "pred_open_weights")

    # ---- F13: equilibrium stability screen (Table 7.4) ----
    stab = stab.sort_values("NE_Stability_Pct", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    pocket = stab["Screen"].str.contains("pocket")
    n_pockets = int(pocket.sum())
    bars = ax.barh(stab["Game"], stab["NE_Stability_Pct"],
                   color=["#D55E00" if p else "#0072B2" for p in pocket],
                   edgecolor="black")
    for b, v, p in zip(bars, stab["NE_Stability_Pct"], pocket):
        if p:
            ax.text(v + 0.7, b.get_y() + b.get_height() / 2,
                    f"{v:.1f}%  stable loss pocket",
                    va="center", fontsize=8, fontweight="bold")
        else:
            ax.text(v - 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                    va="center", ha="right", fontsize=8, color="white",
                    fontweight="bold")
    from matplotlib.patches import Patch as _Patch2
    ax.legend(handles=[_Patch2(facecolor="#D55E00", edgecolor="black",
                               label="Stable loss pocket"),
                       _Patch2(facecolor="#0072B2", edgecolor="black",
                               label="Not a pocket")],
              frameon=True, fontsize=8, loc="lower right")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Focal Nash reproduction across Monte Carlo draws (%)")
    ax.set_title(f"Equilibrium Persistence Across Perturbed Draws ({n_pockets} of {len(stab)} High-Persistence Games)")
    fig.tight_layout()
    savefig(fig, "pred_stability_pockets")

    # ---- F14: five-pillar second screen (Table 7.7) ----
    pil = pd.read_csv(os.path.join(TABLES, "table_7.7_five_pillar_screen.csv"))
    pil = pil.sort_values("Composite", ascending=True).reset_index(drop=True)
    cls_c = {"Bubble risk": "#D55E00", "Boom": "#E69F00", "Buildout": "#009E73"}
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    bars = ax.barh(pil["Archetype"], pil["Composite"],
                   color=[cls_c.get(c, "0.6") for c in pil["Classification"]],
                   edgecolor="black")
    for b, v, c in zip(bars, pil["Composite"], pil["Classification"]):
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f} — {c}",
                va="center", fontsize=8, fontweight="bold")
    ax.set_xlim(0, max(float(pil["Composite"].max()) * 1.45, 0.72))
    ax.set_xlabel("Five-pillar composite (P3/P5 excluded by construction)")
    top_pil = pil.iloc[-1]
    ax.set_title(f"Five-Pillar Vulnerability Screen ({top_pil['Archetype']} Ranked Highest: {top_pil['Classification']})")
    fig.tight_layout()
    savefig(fig, "pred_five_pillar")

    # ---- F15: trapped value vs efficiency (Table 7.3 contestability screen) ----
    con = pd.read_csv(os.path.join(TABLES, "table_7.3_contestability_screen.csv"))
    short = {"Hardware-LLM Wrappers": "HW–Wrap", "Hardware-Foundation Models": "HW–FM",
             "Cloud Providers-LLM Wrappers": "Cloud–Wrap",
             "Cloud Providers-Foundation Models": "Cloud–FM",
             "Hardware-Cloud Providers": "HW–Cloud (core)",
             "Foundation Models-LLM Wrappers": "FM–Wrap"}
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    core_eff = float("nan")
    for _, r in con.iterrows():
        ax.scatter(r["Efficiency_Pct"], r["DWL_$B"], s=160,
                   c="#D55E00" if "Dominant" in str(r["Game_Type"]) else "#0072B2",
                   alpha=0.85, edgecolors="black")
        _core = ("Cloud Providers" in r["Game"] and "Foundation" not in r["Game"]
                 and "Wrappers" not in r["Game"])
        if _core:
            core_eff = float(r["Efficiency_Pct"])
        ax.annotate(short.get(r["Game"], r["Game"]),
                    (r["Efficiency_Pct"], r["DWL_$B"]),
                    fontsize=7, xytext=(-6, 5) if _core else (6, 5),
                    ha="right" if _core else "left",
                    textcoords="offset points",
                    fontweight="bold" if _core else "normal")
    ax.set_xlabel("Game efficiency (%)")
    ax.set_ylabel("Deadweight loss ($B)")
    ax.set_title(f"Bilateral Deadweight Loss vs. Allocative Efficiency (Core Game {core_eff:.1f}% Efficient)")
    ax.text(0.98, 0.06, "Red = inefficient dominant-strategy NE\nBlue = coordination / Hawk-Dove",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            bbox=dict(facecolor="white", edgecolor="0.7"))
    fig.tight_layout()
    savefig(fig, "pred_trapped_vs_efficiency")

    # ---- F16: fragility composite (Table 7.5) ----
    frag = pd.read_csv(os.path.join(TABLES, "table_7.5_fragility_composite.csv")).iloc[0]
    fvals = [float(frag["Circularity"]), float(frag["Critical Deals"]),
             float(frag["Single Point"]), float(frag["Concentration"]),
             float(frag["Inefficiency"])]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    bars = ax.bar([f"Circularity\n{fvals[0]:.3f}", "Critical\ndeals", "Single\npoint",
                   "Concentration", "Inefficiency"],
                  fvals, color=["#D55E00" if v > 0.5 else "#0072B2" for v in fvals],
                  edgecolor="black")
    from matplotlib.patches import Patch as _Patch
    ax.legend(handles=[_Patch(facecolor="#D55E00", edgecolor="black",
                              label="High (> 0.5)"),
                       _Patch(facecolor="#0072B2", edgecolor="black",
                              label="Low (≤ 0.5)")],
              frameon=True, fontsize=8, loc="upper right")
    for b, v in zip(bars, fvals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontsize=8, fontweight="bold")
    ax.axhline(float(frag["Composite"]), color="black", ls="--", lw=1.2)
    ax.text(4.35, float(frag["Composite"]) + 0.03,
            f'Composite {float(frag["Composite"]):.3f} — {frag["Band"]}',
            ha="right", fontsize=8, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Fragility component (0–1)")
    ax.set_title("Systemic Fragility Composite and Component Pillars")
    fig.tight_layout()
    savefig(fig, "pred_fragility")

    # ---- F17: gatekeeper shares (Table 7.2) ----
    gk = pd.read_csv(os.path.join(TABLES, "table_7.2_gatekeeper_index.csv"))
    gk = gk.sort_values("Gatekeeper_Share_Pct", ascending=True).reset_index(drop=True)
    ext = gk["Archetype"].str.contains("external")
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bars = ax.barh(gk["Archetype"], gk["Gatekeeper_Share_Pct"],
                   color=["0.7" if e else "#0072B2" for e in ext], edgecolor="black")
    for b, v in zip(bars, gk["Gatekeeper_Share_Pct"]):
        if v > 0:
            ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                    va="center", fontsize=8)
    hw_gk_row = gk[gk["Archetype"] == "Hardware"]
    hw_gk_pct = float(hw_gk_row["Gatekeeper_Share_Pct"].iloc[0]) if not hw_gk_row.empty else float(gk["Gatekeeper_Share_Pct"].max())
    ax.set_xlabel("Share of inbound stack dependency (%)")
    ax.set_title(f"Inbound Ecosystem Dependency Shares (Hardware Gatekeeper Share: {hw_gk_pct:.1f}%)")
    fig.tight_layout()
    savefig(fig, "pred_gatekeeper")

    # ---- F18 (r): concentration decomposition (Table 7.1) ----
    cd = pd.read_csv(os.path.join(TABLES, "table_7.1_concentration_decomposition.csv"))
    cd = cd.sort_values("HHI_Contribution_Pct", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    bars = ax.barh(cd["Archetype"], cd["HHI_Contribution_Pct"],
                   color=[ARCH_C.get(a, "0.6") for a in cd["Archetype"]],
                   edgecolor="black")
    for b, v, h in zip(bars, cd["HHI_Contribution_Pct"], cd["HHI_Points"]):
        ax.text(v + 0.7, b.get_y() + b.get_height() / 2,
                f"{v:.1f}%  ({h:,.0f} pts)", va="center", fontsize=8)
    ax.set_xlim(0, cd["HHI_Contribution_Pct"].max() * 1.32)
    top2_conc = float(cd["HHI_Contribution_Pct"].nlargest(2).sum())
    tot_hhi = float(cd["HHI_Points"].sum())
    ax.set_xlabel("Share of 4-layer vertical revenue dispersion (%)")
    ax.set_title(f"Vertical Revenue Dispersion Across Stack Layers (Top Two: {top2_conc:.1f}% of {tot_hhi:,.0f}; N=4 Floor 2,500)")
    fig.tight_layout()
    savefig(fig, "pred_concentration")

    # ---- F19 (s): valuation screen flags by archetype ----
    v = pd.read_csv(os.path.join(TABLES, "enhanced_valuation_metrics.csv"))
    cats = ["Hardware", "Cloud Providers", "Foundation Models", "LLM Wrappers"]
    flags = ["Positive", "Neutral", "Negative"]
    flag_c = {"Positive": "#009E73", "Neutral": "0.65", "Negative": "#D55E00"}
    counts = {c: {f: int(((v["category"] == c) & (v["screen_flag"] == f)).sum())
                  for f in flags} for c in cats}
    n_pos = int((v["screen_flag"] == "Positive").sum())
    n_neg = int((v["screen_flag"] == "Negative").sum())
    n_neu = int((v["screen_flag"] == "Neutral").sum())
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(cats))
    bottom = np.zeros(len(cats))
    for f in flags:
        vals = [counts[c][f] for c in cats]
        bars = ax.bar(x, vals, 0.55, bottom=bottom, label=f,
                      color=flag_c[f], edgecolor="black")
        for i, (vv, bb) in enumerate(zip(vals, bottom)):
            if vv > 0:
                ax.text(i, bb + vv / 2, str(vv), ha="center", va="center",
                        fontsize=9, fontweight="bold",
                        color="white" if f != "Neutral" else "black")
        bottom += np.array(vals)
    ax.set_xticks(x, cats, rotation=8, ha="right")
    ax.set_ylabel("Companies screened")
    ax.set_title(f"Firm-Level Valuation Triage Screen ({n_pos} Positive, {n_neg} Negative, {n_neu} Neutral)")
    ax.legend(title="Screen flag", fontsize=8)
    fig.tight_layout()
    savefig(fig, "pred_screen_flags")

    # ================= TABLES =================
    # T-A scenario ledger (live from tables/table_7.11, 7.12, 7.14).
    mild_total = round(mild_total_loss, 1)
    sev_total = round(sev_total_loss, 1)
    r2_total = round(r2_sum, 1)
    act_scale = _act_frame / _base_frame
    _eff_row = _reg_df[_reg_df["Regime"].str.contains("Current-Effective", case=False)]
    _eff_sev = round(float(_eff_row["Total_Severe_$B"].iloc[0]), 1) if not _eff_row.empty else round(sev_total * (_eff_frame / _base_frame), 1)
    _eff_gdp_df = _bb_live.gdp_impact(_eff_sev)
    _eff_g_sev = _eff_gdp_df[(_eff_gdp_df["Channel"] == "Combined") & (_eff_gdp_df["Severity"] == "severe")].iloc[0]
    _eff_cl_b = float(_eff_row["Cloud_Severe_$B"].iloc[0]) if not _eff_row.empty else 114.4
    _sig_sorted = burst.sort_values("Burst_Rank").reset_index(drop=True)
    _sig_r1 = str(_sig_sorted.loc[0, "Archetype"])
    _sig_r2 = str(_sig_sorted.loc[1, "Archetype"])
    scen = pd.DataFrame([
        {"Scenario": "Current-Effective Severe (Dec 9, 2026 cutoff; $0 FY2029 guarantee)",
         "Frame_$B": _eff_frame, "Impair_share": 0.70, "Capex_cut": 0.30,
         "Direct_loss_$B": _eff_sev, "Second_round_$B": f"Cloud #1 (${_eff_cl_b:.1f}B) > FM #2 > HW #3",
         "GDP_loss_$B": round(float(_eff_g_sev["GDP_Loss_$B"]), 1),
         "GDP_share_pct": round(float(_eff_g_sev["GDP_Share_Pct"]), 3),
         "Reading": "Pre-FY2029 effective horizon: Cloud Providers #1"},
        {"Scenario": "Mild (Full Signed Schedule)", "Frame_$B": _base_frame, "Impair_share": 0.30, "Capex_cut": 0.10,
         "Direct_loss_$B": mild_total, "Second_round_$B": "n/a (severe-only)",
         "GDP_loss_$B": round(mtot, 1), "GDP_share_pct": round(mpct, 3),
         "Reading": "Earnings compression, no systemic credit event"},
        {"Scenario": "Severe (Full Signed Schedule; FY2029+ guarantee active)", "Frame_$B": _base_frame, "Impair_share": 0.70,
         "Capex_cut": 0.30, "Direct_loss_$B": sev_total, "Second_round_$B": f"{r2_total:.1f}",
         "GDP_loss_$B": round(stot, 1), "GDP_share_pct": round(spct, 3),
         "Reading": f"Post-FY2029 signed circular schedule: {_sig_r1} #1 > {_sig_r2} #2"},
        {"Scenario": f"Conditional Tranche Activation (scaled x{act_scale:.3f})", "Frame_$B": _act_frame, "Impair_share": 0.70,
         "Capex_cut": 0.30, "Direct_loss_$B": round(sev_total * act_scale, 1),
         "Second_round_$B": f"{round(r2_total * act_scale, 1):.1f} (scaled)",
         "GDP_loss_$B": round(stot * act_scale, 1),
         "GDP_share_pct": round(spct * act_scale, 3), "Reading": f"+$60B milestone activation lifts losses ~{(act_scale-1)*100:.0f}%"},
    ])
    save_table(scen, "pred_A_scenario_ledger")

    # T-B trigger watchlist (parameters stated in tex Sections 9-10 + credit monitor)
    trig = pd.DataFrame([
        {"Rank": 1, "Trigger": "Frontier-lab down-round / post-IPO repricing",
         "Observable": "Public/private valuation multiples, ARR growth, debt conversion", "Current_marker": "Anthropic $1.45T IPO (ANT); OpenAI $1.25T (~$50B ARR); xAI $250B",
         "Tripwire": "ARR growth stalls while cash burn forces dilutive raise"},
        {"Rank": 2, "Trigger": "Conditional tranches lapse",
         "Observable": "Drawdown announcements vs milestone dates", "Current_marker": "~$60B disclosed, unbooked (GOOG $30B milestones, AMZN $20B, NVDA up-to-$10B)",
         "Tripwire": "Deadline passes with no drawdown"},
        {"Rank": 3, "Trigger": "Neocloud refinancing failure",
         "Observable": "GPU-collateral paper spreads; 'strategic' extensions", "Current_marker": "CoreWeave 2031 bond yields 16-18% & >1,000bp CDS; $25.5B mcap",
         "Tripwire": "Failed roll / collateral-class repricing"},
        {"Rank": 4, "Trigger": "Rating/spread contagion",
         "Observable": "Single-name CDS + rating actions in burst order", "Current_marker": "Oracle 5Y 384.87bp (Dec 4 2026, ICE/Markit); S&P BBB- / Moody's Baa2 Neg; $570B pipeline",
         "Tripwire": "Next leveraged name gaps like Oracle"},
        {"Rank": 5, "Trigger": "Hyperscaler capex guidance cut",
         "Observable": "Earnings-call capex language (joint cuts)", "Current_marker": "$735B 2026 guidance sum = demand floor",
         "Tripwire": "Two hyperscalers cut together"},
    ])
    save_table(trig, "pred_B_trigger_watchlist")

    # T-C compact valuation watchlist (top fall-first / fall-furthest names)
    vc = val[["company_name", "category", "market_cap", "pe_ratio", "ev_revenue",
              "circular_revenue_dependency", "sustainability_score", "screen_flag"]].copy()
    vc = vc.sort_values("market_cap", ascending=False)
    vc.columns = ["Company", "Archetype", "MktCap_$B", "PE", "EV_Rev",
                  "Circ_dep", "Sustain", "Screen"]
    save_table(vc, "pred_C_valuation_watchlist")

    # T-D robustness ledger (live Saltelli + stability)
    if not salt_df.empty and "ST" in salt_df.columns:
        s_top = salt_df.sort_values("ST", ascending=False).iloc[0]
        s_circ = salt_df[salt_df["Parameter"].str.contains("circularity", case=False)]
        circ_st = float(s_circ["ST"].iloc[0]) if not s_circ.empty else 0.33
        salt_txt = f"{s_top['Parameter']} top ({float(s_top['ST']):.2f}); circ ST={circ_st:.2f}"
    else:
        salt_txt = "P1 revenue top (0.64); Shared circularity ST=0.33"
    rob = pd.DataFrame([
        {"Attack": "16 one-at-a-time exposure/weight extremes (0.25x-4x)",
         "Burst_rank": f"Holds {int(_jc_live['oat_burst_matches'])}/{int(_jc_live['oat_burst_runs'])} (flips when HW exposure <=0.5x or Cloud >=2x)",
         "Formation_rank": f"Holds {int(_jc_live['oat_formation_matches'])}/{int(_jc_live['oat_formation_runs'])} (FM top across weight swings)",
         "Source": "StructuralEstimationAnalyzer OAT"},
        {"Attack": "300 joint draws (guarantee g~U(0,1), exposure +/-30%, recovery 15-45%)",
         "Burst_rank": (f"Upstream #1 in {_jc_live['upstream_first_pct']:.1f}% "
                        f"(Cloud {_jc_live['cloud_first_pct']:.1f}%, HW {_jc_live['hw_first_pct']:.1f}%, "
                        f"exact 4-rank {_jc_live['burst_exact_pct']:.1f}%, tau={_jc_live['burst_tau']:.2f})"),
         "Formation_rank": (f"{_jc_live['formation_exact_pct']:.1f}% exact 4-rank "
                            f"(FM top {_jc_live['fm_top_pct']:.1f}%, tau={_jc_live['formation_tau']:.2f})"),
         "Source": "Decisive joint-draw check (seed 7)"},
        {"Attack": "2 reseed reruns (12 games)", "Burst_rank": "All replicate in tolerance",
         "Formation_rank": "All replicate in tolerance", "Source": "Seed screen"},
        {"Attack": "Noise 2.5/5/10%", "Burst_rank": f"{core_stab_pct:.1f}% Nash reproduction at base",
         "Formation_rank": "Bands widen, order broadly kept", "Source": "Measurement-noise screen"},
        {"Attack": "Saltelli decomposition", "Burst_rank": salt_txt,
         "Formation_rank": "Circular exposure + exuberance co-drive logit", "Source": "Sensitivity (Table 8.4)"},
    ])
    save_table(rob, "pred_D_robustness_ledger")

    # T-E formation-driver decomposition (transcribe Table 7.10 drivers)
    drv = form[["Archetype", "Circular_Exposure", "Capex_Intensity", "HHI_Share",
                "Exuberance", "Z_Score", "Formation_Prob_Pct", "Prob_Low_Pct", "Prob_High_Pct"]].copy()
    drv.columns = ["Archetype", "Circ_expo", "Capex_int", "HHI_share", "Exuberance",
                   "Z", "Score_pct", "Band_lo", "Band_hi"]
    save_table(drv, "pred_E_formation_drivers")

    # T-F early-warning dashboard (live from Tables 7.7, 7.10, 7.11, 7.15, A.3).
    pil_map = {str(r["Archetype"]): f"{r['Classification']} ({float(r['Composite']):.3f})"
               for _, r in pil.iterrows()}
    a3_col = "Player Category" if "Player Category" in a3.columns else a3.columns[0]
    tier_map = {str(r[a3_col]): f"{r['Tier']} ({float(r['Score']):.3f})"
                for _, r in a3.iterrows()}
    brank_map = {str(r["Archetype"]): int(r["Burst_Rank"]) for _, r in burst.iterrows()}
    cwatch_map = {}
    if "Archetype" in cred.columns and "Watch_Order" in cred.columns:
        cwatch_map = {str(r["Archetype"]): int(r["Watch_Order"]) for _, r in cred.iterrows()}
    ewd = pd.DataFrame([{"Archetype": a,
                         "Formation_base_pct": float(form.set_index("Archetype").loc[a, "Formation_Prob_Pct"]),
                         "Formation_OW_pct": float(ow.set_index("Archetype").loc[a, "OW"]),
                         "Five_pillar": pil_map.get(a, "n/a"),
                         "Stability": tier_map.get(a, "n/a"),
                         "Burst_rank": brank_map.get(a, 0),
                         "Credit_watch": cwatch_map.get(a, brank_map.get(a, 0))}
                        for a in ARCH])
    save_table(ewd, "pred_F_early_warning")

    # T-G burst-timing window: constant-hazard translation of the formation
    # scores into quarters-from-vintage. Hazard h = p / TAU with TAU = 12
    # quarters (stated formation-to-burst lag: 2005->2008 and 1999->2002
    # vintages both run ~3y from dense formation to burst). Median quarters
    # to burst = ln(2)/h. Earliest/latest vary p over the Table 7.10 band at
    # base TAU; fast/slow vary TAU over [8, 20] at base p (the honest
    # uncertainty is the lag, not the band). System row = first-tip hazard
    # (max across archetypes). Scenario arithmetic, not a forecast: move TAU
    # and every quarter moves with it, stated in the Reading column.
    TAU_Q, TAU_FAST, TAU_SLOW = 12.0, 8.0, 20.0
    _LN2 = float(np.log(2.0))

    def _med_q(p_frac, tau):
        return _LN2 / (p_frac / tau) if p_frac > 0 else float("inf")

    _frow = form.set_index("Archetype")
    _trows, _sys = [], {"h": 0.0, "p": 0.0, "p_hi": 0.0, "p_lo": 0.0, "who": ""}
    for a in ARCH:
        p = float(_frow.loc[a, "Formation_Prob_Pct"]) / 100.0
        p_lo = float(_frow.loc[a, "Prob_Low_Pct"]) / 100.0
        p_hi = float(_frow.loc[a, "Prob_High_Pct"]) / 100.0
        h = p / TAU_Q
        med, early, late = _med_q(p, TAU_Q), _med_q(p_hi, TAU_Q), _med_q(p_lo, TAU_Q)
        fast, slow = _med_q(p, TAU_FAST), _med_q(p, TAU_SLOW)
        _trows.append({"Archetype": a, "Formation_pct": round(p * 100, 1),
                       "Hazard_per_q": round(h, 4), "Median_q": round(med, 1),
                       "Earliest_q": round(early, 1), "Latest_q": round(late, 1),
                       "Fast_q": round(fast, 1), "Slow_q": round(slow, 1),
                       "Median_quarter": q_label(med),
                       "Window": f"{q_label(fast)}-{q_label(slow)}",
                       "Reading": f"TAU={TAU_Q:.0f}q stated lag; slow/fast TAU {TAU_SLOW:.0f}/{TAU_FAST:.0f}q"})
        if h > _sys["h"]:
            _sys.update(h=h, p=p, p_hi=p_hi, p_lo=p_lo, who=a)
    _smed = _med_q(_sys["p"], TAU_Q)
    _sfast, _sslow = _med_q(_sys["p"], TAU_FAST), _med_q(_sys["p"], TAU_SLOW)
    _h_indep = sum(r["Hazard_per_q"] for r in _trows)
    _indep_med = _LN2 / _h_indep if _h_indep > 0 else float("inf")
    _trows.append({"Archetype": "System (first-tip)", "Formation_pct": "",
                   "Hazard_per_q": round(_sys["h"], 4),
                   "Median_q": round(_smed, 1),
                   "Earliest_q": round(_med_q(_sys["p_hi"], TAU_Q), 1),
                   "Latest_q": round(_med_q(_sys["p_lo"], TAU_Q), 1),
                   "Fast_q": round(_sfast, 1),
                   "Slow_q": round(_sslow, 1),
                   "Median_quarter": q_label(_smed),
                   "Window": f"{q_label(_sfast)}-{q_label(_sslow)}",
                   "Reading": (f"{_sys['who']} tips first (comonotonic max_i h_i bound; "
                               f"independent sum_i h_i bound = {_indep_med:.1f}q)")})
    tmg = pd.DataFrame(_trows)
    save_table(tmg, "pred_G_burst_timing")

    # T-H company-level burst losses (COMMITTED deals only -- memo rows excluded).
    deals = pd.read_csv(os.path.join(TABLES, "industry_dependencies_enhanced.csv"))
    if "Booking_Status" in deals.columns:
        deals = deals[deals["Booking_Status"].fillna("").astype(str).str.lower() == "committed"].copy()
    _dval = pd.to_numeric(deals["Dependency_Value_Billions"], errors="coerce").fillna(0.0).clip(lower=0.0)
    _dep = deals["Dependent_Player"].fillna("").str.strip()
    _on = deals["Dependency_On"].fillna("").str.lower()
    _DEP_MAP = {"anthropic": "Anthropic", "openai": "OpenAI", "coreweave": "CoreWeave",
                "meta": "Meta (Llama)", "microsoft azure": "Microsoft Azure", "aws": "AWS",
                "nscale/lambda": "Lambda Labs"}
    _ON_MAP = {"nvidia": "NVIDIA", "tpu": "Google (TPU)",
               "azure": "Microsoft Azure", "microsoft": "Microsoft Azure",
               "aws": "AWS", "coreweave": "CoreWeave", "lambda": "Lambda Labs",
               "openai": "OpenAI", "anthropic": "Anthropic", "meta": "Meta (Llama)"}
    _flow = {}
    for _dp, _oo, _vv in zip(_dep, _on, _dval):
        _hit = set()
        if _dp.strip().lower() in _DEP_MAP:
            _hit.add(_DEP_MAP[_dp.strip().lower()])
        for _alias, _co in _ON_MAP.items():
            if _alias in _oo:
                _hit.add(_co)
        for _co in _hit:
            _flow[_co] = _flow.get(_co, 0.0) + float(_vv)
    print(f"  deal-flow attribution (committed only): {len(_flow)} screen companies share "
          f"${sum(_flow.values()):.1f}B attributed flow")
    _brow = burst.set_index("Archetype")
    _hrows = []
    for a in ARCH:
        sub = val[val["category"] == a].copy()
        cap = pd.to_numeric(sub["market_cap"], errors="coerce").fillna(0.0).clip(lower=0.0)
        expo = sub["company_name"].map(_flow).fillna(0.0).clip(lower=0.0)
        if cap.sum() > 0:
            mw = cap / cap.sum()
        else:
            mw = pd.Series([1.0 / len(sub)] * len(sub), index=sub.index)
        if expo.sum() > 0:
            ew = expo / expo.sum()
        else:
            ew = pd.Series([1.0 / len(sub)] * len(sub), index=sub.index)
        sev = float(_brow.loc[a, "Total_Loss_Severe_$B"])
        mild = float(_brow.loc[a, "Total_Loss_Mild_$B"])
        for (nm, c, m, e) in zip(sub["company_name"], cap, mw, ew):
            sm, se = sev * m, sev * e
            mm, me = mild * m, mild * e
            mid = (sm + se) / 2.0
            _hrows.append({"Company": nm, "Archetype": a, "MktCap_$B": round(float(c), 1),
                           "Mcap_wt_pct": round(float(m) * 100, 2),
                           "Expo_wt_pct": round(float(e) * 100, 2),
                           "Severe_mcap_$B": round(sm, 2), "Severe_expo_$B": round(se, 2),
                           "Mild_mcap_$B": round(mm, 2), "Mild_expo_$B": round(me, 2),
                           "Severe_mid_$B": round(mid, 2),
                           "Haircut_severe_pct": min(round(mid / float(c) * 100, 1), 100.0) if c > 0 else 0.0})
    cmp_loss = pd.DataFrame(_hrows).sort_values("Severe_mid_$B", ascending=False).reset_index(drop=True)
    save_table(cmp_loss, "pred_H_company_losses")

    # ---- F(t): burst-timing window ----
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    _tn = tmg.set_index("Archetype").loc[ARCH + ["System (first-tip)"]]
    y = np.arange(len(_tn))
    ax.barh(y, _tn["Slow_q"] - _tn["Fast_q"], left=_tn["Fast_q"], height=0.45,
            color=[ARCH_C.get(a, "0.55") for a in _tn.index], edgecolor="black", linewidth=0.6,
            label="TAU 8-20q sensitivity")
    ax.barh(y, _tn["Latest_q"] - _tn["Earliest_q"], left=_tn["Earliest_q"], height=0.22,
            color="white", edgecolor="black", linewidth=0.8, label="Formation-band window")
    ax.scatter(_tn["Median_q"], y, s=70, marker="D", color="black", zorder=5, label="Median (TAU 12q)")
    anns = []
    for i, (m, q) in enumerate(zip(_tn["Median_q"], _tn["Median_quarter"])):
        anns.append(ax.text(m + 0.9, i, f"{m:.1f}q ({q})", va="center", fontsize=8,
                            bbox=dict(facecolor="white", edgecolor="none", pad=1)))
    _assert_no_overlap(fig, anns, "pred_timing_window")
    ax.set_yticks(y, _tn.index)
    ax.set_xlabel("Quarters from December 2026 vintage")
    ax.set_title("Conditional Hazard-Implied Horizon Windows by Archetype")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "pred_timing_window")

    # ---- F(u): company-level severe losses, top 8 ----
    top8 = cmp_loss.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    y = np.arange(len(top8))
    ax.barh(y - 0.2, top8["Severe_mcap_$B"], 0.4, label="Severe, mcap basis",
            color=OI[0], edgecolor="black", linewidth=0.6)
    ax.barh(y + 0.2, top8["Severe_expo_$B"], 0.4, label="Severe, exposure basis",
            color=OI[1], edgecolor="black", linewidth=0.6)
    anns = []
    for i, (m, e) in enumerate(zip(top8["Severe_mcap_$B"], top8["Severe_expo_$B"])):
        anns.append(ax.text(m + max(top8["Severe_mcap_$B"].max(),
                                    top8["Severe_expo_$B"].max()) * 0.02, i - 0.2,
                            f"{m:.1f}", va="center", fontsize=7))
        anns.append(ax.text(e + max(top8["Severe_mcap_$B"].max(),
                                    top8["Severe_expo_$B"].max()) * 0.02, i + 0.2,
                            f"{e:.1f}", va="center", fontsize=7))
    _assert_no_overlap(fig, anns, "pred_company_losses")
    ax.set_yticks(y, top8["Company"])
    ax.set_xlabel("Severe burst loss ($B)")
    ax.set_title("Top-8 Firm-Level Severe Burst Losses by Allocation Basis")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "pred_company_losses")

    # T-K expected burst losses (quant memo): independent of weekly price history.
    _pmap = {a: float(tmg.set_index("Archetype").loc[a, "Formation_pct"]) / 100.0
             for a in ARCH}
    _krows = []
    for _, _r in cmp_loss.iterrows():
        _p = _pmap[_r["Archetype"]]
        _mild = round((float(_r["Mild_mcap_$B"]) + float(_r["Mild_expo_$B"])) / 2.0, 2)
        _sev = float(_r["Severe_mid_$B"])
        _exp = round(_p * _sev + (1.0 - _p) * _mild, 2)
        _cap = float(_r["MktCap_$B"])
        _drv = ("deal-flow" if float(_r["Severe_expo_$B"]) >= float(_r["Severe_mcap_$B"])
                else "size")
        _krows.append({"Company": _r["Company"], "Archetype": _r["Archetype"],
                       "P_burst_pct": round(_p * 100, 1),
                       "Mild_mid_$B": _mild, "Severe_mid_$B": _sev,
                       "E_loss_$B": _exp,
                       "E_haircut_pct": (min(round(_exp / _cap * 100, 1), 100.0)
                                         if _cap > 0 else 0.0),
                       "Driver": _drv,
                       "Reading": (f"P_burst = {_r['Archetype']} formation "
                                   f"{_p * 100:.1f}% (upper-bound convention); "
                                   f"severe loss is {_drv}-driven")})
    exp_loss = pd.DataFrame(_krows).sort_values("E_loss_$B", ascending=False)
    exp_loss = exp_loss.reset_index(drop=True)
    save_table(exp_loss, "pred_K_expected_losses")
    print(f"  expected losses: top E_loss {exp_loss['Company'].iloc[0]} "
          f"${exp_loss['E_loss_$B'].iloc[0]:.1f}B")

    # ---- F(x): expected losses, top 10 ----
    top10 = exp_loss.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y = np.arange(len(top10))
    _e = top10["E_loss_$B"].to_numpy(dtype=float)
    _lo = top10["Mild_mid_$B"].to_numpy(dtype=float)
    _hi = top10["Severe_mid_$B"].to_numpy(dtype=float)
    ax.barh(y, _e, height=0.55, color=OI[0], edgecolor="black", linewidth=0.6,
            xerr=[np.maximum(_e - _lo, 0.0), np.maximum(_hi - _e, 0.0)],
            ecolor="black", capsize=3,
            label="Expected loss (whiskers: mild-mid to severe-mid)")
    anns = [ax.text(h + _hi.max() * 0.015, i, f"${v:.1f}B", va="center", fontsize=7)
            for i, v, h in zip(range(len(_e)), _e, _hi)]
    _assert_no_overlap(fig, anns, "pred_expected_losses")
    ax.set_yticks(y, top10["Company"])
    ax.set_xlabel("Expected burst loss ($B)")
    ax.set_title("Top-10 Probability-Weighted Expected Firm Losses and Severity Ranges")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "pred_expected_losses")

    # T-I / T-J / T-L / T-M: price gauges + ML horse-race (require tables/price_history_weekly.csv).
    price_csv = os.path.join(TABLES, "price_history_weekly.csv")
    if os.path.exists(price_csv):
        pxw = pd.read_csv(price_csv, parse_dates=["Date"]).sort_values(["Ticker", "Date"])
        _CONTEXTS = [("NVDA", "2026-12-09", "current"),
                     ("QQQ", "2026-12-09", "current"),
                     ("SPY", "2026-12-09", "current"),
                     ("SPY", "2007-10-31", "sensitivity"),
                     ("QQQ", "2000-03-31", "sensitivity"),
                     ("SPY", "2025-02-28", "specificity")]
        _grows, _ctx = [], {}
        for ticker, asof, check in _CONTEXTS:
            sub = pxw[(pxw["Ticker"] == ticker) & (pxw["Date"] <= asof)]
            sub = sub.sort_values("Date").reset_index(drop=True)
            if sub.empty:
                continue
            y = np.log(np.maximum(sub["AdjClose"].to_numpy(dtype=float), 1e-12))
            n = len(sub)
            ts = {L: round(convex_tstat(y[n - L:]), 2) for L in CONVEX_WINDOWS if L <= n}
            cmax = max(ts.values()) if ts else float("nan")
            feats = price_features(sub["AdjClose"].to_numpy(dtype=float))
            scores, regimes, tops, _ = hazard_frame(feats)
            hz = float(scores.iloc[n - 1]) if n - 1 in scores.index else float("nan")
            rg = str(regimes.iloc[n - 1])
            tp = str(tops.iloc[n - 1])
            verdict = ("FIRES" if (np.isfinite(cmax) and cmax >= CONVEX_FIRE_T) else "quiet")
            _ctx[(ticker, asof)] = {"n": n, "ts": ts, "hazard": hz}
            _grows.append({"Name": ticker, "Asof": str(sub["Date"].iloc[-1].date()),
                           "Convex_t26": ts.get(26, ""), "Convex_t52": ts.get(52, ""),
                           "Convex_t78": ts.get(78, ""),
                           "Convex_max": round(cmax, 2) if np.isfinite(cmax) else np.nan,
                           "Convex_verdict": verdict,
                           "Hazard": round(hz, 1) if np.isfinite(hz) else np.nan,
                           "Regime": rg, "Top_factor": tp, "Check": check,
                           "Reading": ("1y-window acceleration with 6mo/18mo context; "
                                       "hazard 0-100, regime scales sensitivity")})
        gauges = pd.DataFrame(_grows)
        save_table(gauges, "pred_I_price_gauges")
        _spy = pxw[pxw["Ticker"] == "SPY"].sort_values("Date").reset_index(drop=True)
        _sfeats = price_features(_spy["AdjClose"].to_numpy(dtype=float))
        _sscores, _, _, _ = hazard_frame(_sfeats)
        _cc = crash_capture(_spy["AdjClose"].to_numpy(dtype=float), _sscores)
        cap = pd.DataFrame([
            {"Metric": "Crash weeks (>=20% drawdown, SPY 2000-2026)", "Value": _cc["crash_weeks"]},
            {"Metric": "Scored weeks", "Value": _cc["weeks"]},
            {"Metric": "Top-quintile threshold", "Value": round(_cc["threshold"], 1)},
            {"Metric": "Crash-week capture share", "Value": round(_cc["capture"], 3)},
            {"Metric": "Baseline share", "Value": 0.20},
            {"Metric": "Lift over baseline", "Value": round(_cc["lift"], 2)},
        ])
        save_table(cap, "pred_J_gauge_backtest")
        print(f"  gauge backtest: capture {_cc['capture']:.3f}, lift {_cc['lift']:.2f}")

        # T-L timing rationale
        _sys = tmg.set_index("Archetype").loc["System (first-tip)"]
        _sys_med = float(_sys["Median_q"])
        _fm_pct = float(tmg.set_index("Archetype").loc["Foundation Models", "Formation_pct"])
        _nv = gauges[(gauges["Name"] == "NVDA") & (gauges["Check"] == "current")].iloc[0]
        _qq = gauges[(gauges["Name"] == "QQQ") & (gauges["Check"] == "current")].iloc[0]
        _sp = gauges[(gauges["Name"] == "SPY") & (gauges["Check"] == "current")].iloc[0]
        _q00 = gauges[(gauges["Name"] == "QQQ") & (gauges["Check"] == "sensitivity")].iloc[0]
        _s07 = gauges[(gauges["Name"] == "SPY") & (gauges["Check"] == "sensitivity")].iloc[0]
        _CALM_CREDIT = 1.0
        _cond = round(_sys_med + _CALM_CREDIT, 1)
        _lrows = [
            {"Reason": "Hazard base — system first-tip",
             "Detail": (f"{_sys['Reading']}: FM formation {_fm_pct:.1f}% x TAU=12q "
                        f"stated lag -> median {_sys_med:.1f}q ({_sys['Median_quarter']}); "
                        f"slow/fast {_sys['Fast_q']:.1f}-{_sys['Slow_q']:.1f}q"),
             "Adj_q": 0.0, "Weight": "High"},
            {"Reason": "Trigger conditioning — calm credit",
             "Detail": ("no pred_B tripwire reads tripped on Sept-2026 price evidence "
                        f"(hazard on NVDA/QQQ/SPY: {float(_nv['Hazard']):.0f} [{_nv['Regime']}]/"
                        f"{float(_qq['Hazard']):.0f} [{_qq['Regime']}]/"
                        f"{float(_sp['Hazard']):.0f} [{_sp['Regime']}]); "
                        "stated +1q judgment, not a measurement"),
             "Adj_q": _CALM_CREDIT, "Weight": "Medium"},
            {"Reason": "Gauge triangulation — acceleration without stress",
             "Detail": (f"NVDA convex-max {float(_nv['Convex_max']):.1f} (fires at 2.0) "
                        f"with hazard {float(_nv['Hazard']):.0f} ({_nv['Regime']}) vs QQQ@Mar'00 "
                        f"{float(_q00['Convex_max']):.1f}/hazard {float(_q00['Hazard']):.0f} "
                        f"and SPY@Oct'07 {float(_s07['Convex_max']):.1f}/hazard "
                        f"{float(_s07['Hazard']):.0f}: no pull-forward"),
             "Adj_q": 0.0, "Weight": "Medium"},
            {"Reason": "Precedent topping lag",
             "Detail": ("2000/2007 tops preceded crash-week clusters by 2-8 quarters; "
                        "supports window width, not the median"),
             "Adj_q": 0.0, "Weight": "Low"},
            {"Reason": "CONDITIONAL CALL (level)",
             "Detail": (f"median {_cond:.1f}q ({q_label(_cond)}); window "
                        f"{q_label(float(_sys['Fast_q']) + _CALM_CREDIT)}-"
                        f"{q_label(float(_sys['Slow_q']) + _CALM_CREDIT)} (system TAU "
                        "8-20q band shifted by the calm credit)"),
             "Adj_q": _cond, "Weight": "High"},
        ]
        for _credit, _label in ((0.0, "no calm credit"), (2.0, "double calm credit")):
            _lvl = round(_sys_med + _credit, 1)
            _lrows.append({"Reason": f"Sensitivity — {_label} (level)",
                           "Detail": f"median {_lvl:.1f}q ({q_label(_lvl)})",
                           "Adj_q": _lvl, "Weight": "Low"})
        rationale = pd.DataFrame(_lrows)
        save_table(rationale, "pred_L_timing_rationale")
        print(f"  conditional call: {_cond:.1f}q ({q_label(_cond)})")

        # ---- F(w): gauges across contexts ----
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
        _labels = [f"{r['Name']}@{r['Asof'][:7]}" for _, r in gauges.iterrows()]
        x = np.arange(len(gauges))
        _ct = gauges["Convex_max"].to_numpy(dtype=float)
        ax1.bar(x, _ct, color=[OI[1] if v >= CONVEX_FIRE_T else "0.7" for v in _ct],
                edgecolor="black", linewidth=0.6)
        ax1.axhline(CONVEX_FIRE_T, color="red", ls="--", lw=1)
        ax1.text(len(gauges) - 1, CONVEX_FIRE_T + 0.15, "fires at 2.0", ha="right",
                 fontsize=8, color="red")
        ax1.set_ylabel("Convexity max t-stat")
        ax1.set_title("Market-Implied Stress Gauges Across Current and Historical Benchmarks")
        _hz = gauges["Hazard"].to_numpy(dtype=float)
        _regc = {"High": OI[1], "Mid": OI[5], "Low": OI[2]}
        ax2.bar(x, _hz, color=[_regc.get(r, "0.7") for r in gauges["Regime"]],
                edgecolor="black", linewidth=0.6)
        ax2.set_ylabel("Hazard score")
        ax2.set_xticks(x, _labels, rotation=10, ha="right")
        ax2.set_ylim(0, 105)
        anns = []
        for i, (c, h) in enumerate(zip(_ct, _hz)):
            if np.isfinite(c):
                if c >= 0:
                    anns.append(ax1.text(i, c + 0.25, f"{c:.1f}", ha="center",
                                         va="bottom", fontsize=8))
                else:
                    anns.append(ax1.text(i, c - 0.4, f"{c:.1f}", ha="center",
                                         va="top", fontsize=8))
            if np.isfinite(h):
                anns.append(ax2.text(i, h + 1.5, f"{h:.0f}", ha="center", fontsize=8))
        _assert_no_overlap(fig, anns, "pred_gauge_backtest")
        fig.tight_layout()
        savefig(fig, "pred_gauge_backtest")

        # ---- F(y): timing rationale bridge ----
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        _steps = ["Hazard base", "+ triggers", "+ gauges", "+ precedent", "Conditional"]
        _lvls = [_sys_med, _sys_med + _CALM_CREDIT, _sys_med + _CALM_CREDIT,
                 _sys_med + _CALM_CREDIT, _cond]
        x = np.arange(len(_steps))
        ax.bar(x, _lvls, color=["0.7", "0.7", "0.7", "0.7", OI[1]],
               edgecolor="black", linewidth=0.6)
        anns = [ax.text(i, v + 0.25, f"{v:.1f}q\n({q_label(v)})", ha="center",
                        va="bottom", fontsize=8,
                        fontweight="bold" if i == len(_steps) - 1 else "normal")
                for i, v in enumerate(_lvls)]
        _assert_no_overlap(fig, anns, "pred_timing_call")
        ax.set_xticks(x, _steps)
        ax.set_ylabel("Quarters from December 2026 vintage")
        ax.set_ylim(0, max(_lvls) + 3.5)
        ax.set_title("Conditional Horizon Bridge from Base Hazard Clock")
        fig.tight_layout()
        savefig(fig, "pred_timing_call")

        # T-M ML horse-race (RSI evaluation, negative result): 3-feature L2
        # logistic crash model (dd/dur/vol) vs the stated-weight hazard on two
        # forward walk-forward fits (FULL, WF) plus one reverse-time cross-era
        # diagnostic (REV train 2007+, tested backward on 2000-06). Both models
        # are trained and scored on identical post-warmup weeks (valid_mask).
        _spx = _spy["AdjClose"].to_numpy(dtype=float)
        _sX = _sfeats[ML_FEATS].to_numpy(dtype=float)
        _sbase = _sscores.to_numpy(dtype=float)
        _valid = np.isfinite(_sbase) & np.all(np.isfinite(_sX), axis=1)
        _speak = np.maximum.accumulate(_spx)
        _sy = np.where(_speak > 0, (_speak - _spx) / _speak, 0.0)
        _sy = (_sy >= 0.20).astype(int)
        _sdates = _spy["Date"].to_numpy(dtype="datetime64[D]")
        _WF = (_sdates < np.datetime64(ML_CUTOFFS["wf"])) & _valid
        _MID = ((_sdates >= np.datetime64(ML_CUTOFFS["wf"]))
                & (_sdates < np.datetime64(ML_CUTOFFS["late"]))) & _valid
        _LATE = (_sdates >= np.datetime64(ML_CUTOFFS["late"])) & _valid
        _mrows = []
        for _fname, _ftr in (("FULL train 2000-15", _WF | _MID),
                             ("WF train 2000-06", _WF),
                             ("REV train 2007+ (reverse-time)", _MID | _LATE)):
            _mu, _sd = standardize_fit(_sX[_ftr])
            _Z = np.where(_valid[:, None], (_sX - _mu) / _sd, np.nan)
            _clf = fit_crash_logit(_Z[_ftr], _sy[_ftr])
            _p = np.full(len(_spx), np.nan)
            _p[_valid] = _clf.predict_proba(_Z[_valid])[:, 1]
            _eras = {"train": _ftr}
            if _fname.startswith("FULL"):
                _eras["late-test"] = _LATE
            elif _fname.startswith("WF"):
                _eras.update({"wf-test": _MID, "late-test": _LATE})
            else:
                _eras["rev-test"] = _WF
            for _ename, _era in _eras.items():
                _gm = era_scores(_sy, _p, _era)
                _gb = era_scores(_sy, _sbase, _era)
                _mrows.append({"Fit": _fname, "Context": _ename,
                               "N_crash": _gm["n_crash"],
                               "Model_cap": round(_gm["capture"], 3),
                               "Base_cap": round(_gb["capture"], 3),
                               "Model_auc": round(_gm["auc"], 3),
                               "Base_auc": round(_gb["auc"], 3),
                               "Winner": ("model" if _gm["capture"] > _gb["capture"]
                                          else "base" if _gb["capture"] > _gm["capture"]
                                          else "tie"),
                               "Coef_dd": round(float(_clf.coef_[0][0]), 3),
                               "Coef_dur": round(float(_clf.coef_[0][1]), 3),
                               "Coef_vol": round(float(_clf.coef_[0][2]), 3)})
        mlrace = pd.DataFrame(_mrows)
        save_table(mlrace, "pred_M_ml_horserace")
        _oos = mlrace[mlrace["Context"].str.contains("test")]
        print(f"  ML horse-race: OOS winners {list(_oos['Winner'])}")

        # ---- F(z): ML horse-race, cross-era out-of-sample capture ----
        _zlab = (_oos["Fit"].str.split().str[0] + ": " + _oos["Context"]).tolist()
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        x = np.arange(len(_oos))
        ax.bar(x - 0.2, _oos["Model_cap"], 0.4, label="L2 logit (cross-era fit)",
               color=OI[0], edgecolor="black", linewidth=0.6)
        ax.bar(x + 0.2, _oos["Base_cap"], 0.4, label="Stated-weight hazard",
               color=OI[2], edgecolor="black", linewidth=0.6)
        anns = []
        for i, (m, b) in enumerate(zip(_oos["Model_cap"], _oos["Base_cap"])):
            if np.isfinite(m):
                anns.append(ax.text(i - 0.2, m + 0.02, f"{m:.2f}", ha="center", fontsize=8))
            if np.isfinite(b):
                anns.append(ax.text(i + 0.2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8))
        _assert_no_overlap(fig, anns, "pred_ml_horserace")
        ax.set_xticks(x, _zlab, rotation=8, ha="right")
        ax.set_ylabel("Crash-week capture share")
        ymax = float(np.nanmax([_oos["Model_cap"].max(), _oos["Base_cap"].max(), 0.75]))
        ax.set_ylim(0, ymax + 0.25)
        ax.set_title("Out-of-Sample Crash-Week Capture: Fitted L2 Logit vs. Fixed Hazard")
        ax.legend(fontsize=8)
        fig.tight_layout()
        savefig(fig, "pred_ml_horserace")
    else:
        print(f"  WARNING: {price_csv} not found; skipping price-gauge and ML horse-race "
              "tables/figures (pred_I, pred_J, pred_L, pred_M).")

    idx = pd.DataFrame([
        {"stem": "pred_A_scenario_ledger", "figures": "pred_scenario_ladder, pred_gdp_waterfall",
         "use": "Section 10 scenarios: mild/severe/activation ledger"},
        {"stem": "pred_B_trigger_watchlist", "figures": "pred_valuation_scatter",
         "use": "Section 9 triggers: observable + tripwire per trigger"},
        {"stem": "pred_C_valuation_watchlist", "figures": "pred_valuation_scatter",
         "use": "Section 11 watchlist: 23-company screen, compact"},
        {"stem": "pred_D_robustness_ledger", "figures": "pred_robustness_survival",
         "use": "Section 8 stress record: burst vs formation survival split"},
        {"stem": "pred_E_formation_drivers", "figures": "pred_formation_bands",
         "use": "Section 6 bubble scores: driver decomposition + bands"},
        {"stem": "pred_F_early_warning", "figures": "pred_open_weights",
         "use": "Sections 6-7: five-screen early-warning dashboard per archetype"},
        {"stem": "pred_G_burst_timing", "figures": "pred_timing_window",
         "use": "Burst-timing addendum: hazard-implied window + median per archetype (Dec 2026 vintage)"},
        {"stem": "pred_H_company_losses", "figures": "pred_company_losses",
         "use": "Burst-loss addendum: 23-company severe/mild split on mcap and exposure bases"},
        {"stem": "pred_I_price_gauges", "figures": "pred_gauge_backtest",
         "use": "Price gauges: convexity t-stats + hazard per context (live + frozen backtests)"},
        {"stem": "pred_J_gauge_backtest", "figures": "pred_gauge_backtest",
         "use": "Hazard backtest: SPY crash-week capture vs baseline, stated weights"},
        {"stem": "pred_K_expected_losses", "figures": "pred_expected_losses",
         "use": "Quant memo: per-player expected burst loss (severity blend) with driver"},
        {"stem": "pred_L_timing_rationale", "figures": "pred_timing_call",
         "use": "Quant memo: why-ledger behind the conditional burst-timing call"},
        {"stem": "pred_M_ml_horserace", "figures": "pred_ml_horserace",
         "use": "RSI evaluation: L2-logit vs stated hazard, cross-era scoreboard (negative: no stable winner)"},
    ])
    idx.to_csv(os.path.join(TABLES, "pred_tables_index.csv"), index=False)
    print("  wrote tables/pred_tables_index.csv")
    print(f"  synergy check: combined DWL reduction ${float(synergy['Combined_DWL_Reduction_$B'].iloc[0]):.1f}B, "
          f"ratio {float(synergy['Synergy_Ratio'].iloc[0]):.3f}")

if __name__ == "__main__":
    main()
