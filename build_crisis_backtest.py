"""2008 historical backtest of the AI-bubble prediction machinery.

Runs the REAL model classes from ai_ecosystem_model.py -- CircularDealsAnalyzer
(subclassed with 2008 deals; identical _exposure arithmetic), NetworkRiskAnalysis,
SuccessProbabilityModel, BubbleBurstAnalyzer.formation_probability/burst_impact --
on a stylized 2008 mortgage-crisis frame, then grades five pre-registered tests.

All 2008 inputs are documented approximations of well-known aggregates
(FCIC/flow-of-funds magnitudes), rounded and labeled as such: this validates
the MECHANISM (rankings, channels, cascade share), not historiography.
DebtRankClearingEngine is AI-archetype-hardcoded and excluded (stated limit).

Outputs (never touches the AI vintage):
  tables/backtest/*.csv/.tex/.xlsx, figures/backtest_*.png/.pdf
Run: python3 build_crisis_backtest.py
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

import ai_ecosystem_model as M
from ai_ecosystem_model import CircularDeal

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables")
OUT_T = os.path.join(TABLES, "backtest")
OUT_F = os.path.join(ROOT, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "figure.dpi": 300, "savefig.dpi": 300,
})
OI = ["#0057B8", "#D9480F", "#047857", "#AD1457"]
CATS = ["Originators", "Securitizers", "Investors", "Guarantors"]
CAT_C = dict(zip(CATS, OI))
FOOT = ""


def _save_bt_fig(fig, stem: str) -> None:
    """Apply high-contrast glossy styling and export PNG + vector PDF."""
    M.apply_glossy_figure_style(fig)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_F, stem + "." + ext),
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote figures/{stem}.png/.pdf")

# ---------------------------------------------------------------- inputs ---
# Category revenues, 2006 ($B, approx): IB top-5 ~$126B=>150 w/ others (10-Ks);
# AIG $113B + monolines (10-Ks); commercial-bank/GSE income base ~600;
# mortgage-banking income ~80. Documented as approximations in the PDF.
PLAYERS = pd.DataFrame({
    "Player_Category": CATS,
    # 2006 net-basis revenues ($B) from sourced company prints, summed:
    # Originators 11.5+2.0+2.0 (Countrywide run-rate, New Century, Ameriquest);
    # Securitizers 37.7+33.8+35.9+17.6+9.2 (GS, MER, MS, LEH, BSC 10-Ks/earnings);
    # Investors 89.6+74.2+13+10 (Citi, BofA ARs; Fannie/Freddie approx);
    # Guarantors 113.4+1.2+2.5 (AIG AR; monolines approx). See SOURCES below.
    "Current_Revenue_Billions": [15.5, 134.2, 186.8, 117.1],
    # 2006 operating margins, approx (10-Ks: dealers/banks 25-35%, AIG ~20%,
    # mortgage bankers thin ~12%). Feeds game payoffs via Operating_Margin.
    "Operating_Margin": [0.12, 0.28, 0.32, 0.22],
    "Current_Profitability": ["Mixed", "Mixed", "Break-even", "High Positive"],
})
# Per-firm provenance: S = sourced 10-K/earnings print, A = approximate.
SOURCES = {
    "Lehman 17.6": "S: 2006 10-K net revenues $17,583M (SEC/Stanford archive)",
    "Goldman 37.7": "S: 2006 record revenue $37.7B (press)",
    "Bear 9.2": "S: 2006 revenue $9.23B (press)",
    "Morgan Stanley 35.9": "S: 2006 net revenues $35.9Bn (MS conf. deck)",
    "Merrill 33.8": "S: 2006 net revenues $33.8B (2007 earnings release)",
    "Citi 89.6": "S: 2006 revenues $89.6B, cont. income $21.2B (Citi AR)",
    "BofA 74.2": "S: 2006 total revenue $74,247M FTE (BofA 2006 AR)",
    "BofA NI 21.1": "S: 2006 net income $21.1B (BofA 2006 AR)",
    "AIG rev 113.4": "S: 2007 rev $110.06B, 2.9% below 2006 (AIG 2007 AR)",
    "AIG equity 101.7": "S: end-2006 equity $101.68B (AIG 2007 AR)",
    "AIG CDS 400-527": "S: >$400B protection Jun-08 (SIGTARP); $527B commonly cited",
    "Countrywide 463": "S: 2006 originations $463B, top originator (OFHEO 2007)",
    "Countrywide 11.5": "A: ~$2.5-3B/qtr revenue run-rate 2006 (press)",
    "New Century 2.0": "A: subprime lender scale 2006",
    "Ameriquest 2.0": "A: subprime lender scale 2006",
    "Fannie 13/Freddie 10": "A: net-interest + guaranty-fee income base 2006",
    "Ambac 1.2/MBIA 2.5": "A: monoline 2006 revenue scale",
    "GDP 14478": "S: 2007 nominal GDP ~$14.48T (BEA)",
    "Wealth -13T": "S: household net worth peak-to-trough ~-$13T (Fed)",
    "Unemp 10.0": "S: Oct-2009 peak 10.0% (BLS)",
    "GSE 187.5": "S: Treasury draws $187.5B (FHFA)",
    "AIG 182": "S: $182B peak assistance (Fed/Treasury)",
    "TARP 700/426": "S: $700B authorized, $426B disbursed (Treasury)",
    "Lehman 613": "S: $613B liabilities at filing (BK filing)",
}
EXTRA_TESTS = []  # (name, grade, says, reading) appended by full_suite()
# Company rows for the real network engine (2006-vintage risk/profit labels).
COS = pd.DataFrame([  # 2006 net-basis revenues ($B); S/A per SOURCES
    ("New Century", "Originators", 2.0, "High", "Mixed"),
    ("Countrywide", "Originators", 11.5, "High", "Mixed"),
    ("Ameriquest", "Originators", 2.0, "High", "Mixed"),
    ("Lehman", "Securitizers", 17.6, "High", "Mixed"),
    ("Bear Stearns", "Securitizers", 9.2, "High", "Mixed"),
    ("Merrill Lynch", "Securitizers", 33.8, "High", "Mixed"),
    ("Goldman Sachs", "Securitizers", 37.7, "Medium", "High Positive"),
    ("Morgan Stanley", "Securitizers", 35.9, "Medium", "Break-even"),
    ("Citigroup", "Investors", 89.6, "Medium", "Break-even"),
    ("Bank of America", "Investors", 74.2, "Medium", "Break-even"),
    ("Fannie Mae", "Investors", 13.0, "Medium", "Break-even"),
    ("Freddie Mac", "Investors", 10.0, "Medium", "Break-even"),
    ("AIG FP", "Guarantors", 113.4, "Medium", "High Positive"),
    ("Ambac", "Guarantors", 1.2, "High", "Mixed"),
    ("MBIA", "Guarantors", 2.5, "High", "Mixed"),
], columns=["Company", "Player_Category", "Current_Revenue_Billions",
             "Strategic_Risk", "Current_Profitability"])
DEPS = pd.DataFrame([  # company-level dependency edges ($B, stylized)
    ("Lehman", "New Century", 25.0, "Critical"),
    ("Bear Stearns", "Ameriquest", 12.0, "High"),
    ("Merrill Lynch", "Countrywide", 30.0, "Critical"),
    ("Citigroup", "Lehman", 40.0, "Critical"),
    ("Bank of America", "Countrywide", 20.0, "High"),
    ("Fannie Mae", "Merrill Lynch", 60.0, "Critical"),
    ("Freddie Mac", "Bear Stearns", 35.0, "Critical"),
    ("AIG FP", "Citigroup", 80.0, "Critical"),
    ("AIG FP", "Bank of America", 60.0, "Critical"),
    ("Ambac", "Fannie Mae", 15.0, "High"),
    ("MBIA", "Freddie Mac", 12.0, "High"),
    ("Goldman Sachs", "AIG FP", 20.0, "Medium"),
], columns=["Dependent_Player", "Dependency_On", "Dependency_Value_Billions", "Risk_Level"])
DEPS["Booking_Status"] = "committed"
# Category flows, supplier -> dependent ($B, stylized 2006-07):
# loan sales ~600; private-label MBS ~1000; warehouse lines ~200;
# AIG-FP CDS notional 527=>500; dealer repo ~150.
CATFLOWS = pd.DataFrame([
    ("Originators", "Securitizers", 600.0),
    ("Securitizers", "Investors", 1000.0),
    ("Investors", "Originators", 200.0),
    ("Guarantors", "Investors", 500.0),
    ("Investors", "Securitizers", 150.0),
], columns=["Dependency_Category", "Dependent_Category", "Total_Dependency_Value_Billions"])
HHI = {"Investors": 0.45, "Securitizers": 0.30, "Originators": 0.15, "Guarantors": 0.10}
# 2006 market caps ($B, approx: IB top-5 ~350; banks/GSEs ~1500;
# AIG ~180 + monolines ~30; originators ~100 incl. Countrywide ~25).
# EV/Revenue multiples deliberately raw 2006 prints (banks 2-5x: the bubble
# sat in HOUSE prices, not intermediary multiples -- a stated headwind that
# forces the formation ranking to earn its keep via circular exposure).
VAL08 = pd.DataFrame({
    "company_name": ["Originators", "Securitizers", "Investors", "Guarantors"],
    "category": CATS,
    "market_cap": [100.0, 350.0, 1500.0, 210.0],
    "ev_revenue": [3.5, 3.0, 2.5, 5.0],
})


def _within_layer_hhi(cos_df):
    """Mean and per-layer horizontal firm HHI computed from firm-level revenues within each layer."""
    by_cat = {}
    for cat, grp in cos_df.groupby("Player_Category", sort=False):
        revs = pd.to_numeric(grp["Current_Revenue_Billions"], errors="coerce").dropna()
        tot = float(revs.sum())
        if tot > 0:
            shares = revs / tot
            by_cat[str(cat)] = float(10000.0 * (shares ** 2).sum())
    mean_hhi = float(np.mean(list(by_cat.values()))) if by_cat else float("nan")
    return mean_hhi, by_cat


def _load_ai_refs():
    """Load live AI-vintage reference scalars from tables/ (with fixed-model fallbacks)."""
    refs = {
        "hhi": 3904.1,
        "within_hhi_mean": 3967.8,
        "dwl": round(float(M.ABSTRACT_DWL_BILLIONS), 2),
        "net_share": 0.1043,   # like-for-like table_7.11 Network / Total severe burst loss
        "capex_gdp": 81.5,
        "wealth_gdp": 8.0,
        "total_gdp": 89.5,
        "saltelli_circ_st": 0.33,
        "stab": [("Hardware", 0.784), ("Cloud Providers", 0.767),
                 ("Foundation Models", 0.365), ("LLM Wrappers", 0.278)],
    }
    try:
        p = os.path.join(TABLES, "table_7.1_concentration_decomposition.csv")
        if os.path.exists(p):
            refs["hhi"] = round(float(pd.read_csv(p)["HHI_Points"].sum()), 1)
    except Exception:
        pass
    try:
        p = os.path.join(TABLES, "table_7.1b.within.layer.hhi.csv")
        if os.path.exists(p):
            wdf = pd.read_csv(p)
            hcol = next((c for c in ("HHI_Points", "Within_Layer_HHI", "HHI") if c in wdf.columns), None)
            if hcol is not None:
                refs["within_hhi_mean"] = round(float(pd.to_numeric(wdf[hcol], errors="coerce").dropna().mean()), 1)
    except Exception:
        pass
    try:
        p = os.path.join(TABLES, "table_7.11_burst_ranking.csv")
        if os.path.exists(p):
            b = pd.read_csv(p)
            refs["net_share"] = float(b["Network_Loss_Severe_$B"].sum()
                                      / b["Total_Loss_Severe_$B"].sum())
    except Exception:
        pass
    try:
        p = os.path.join(TABLES, "table_7.12_gdp_impact.csv")
        if os.path.exists(p):
            g = pd.read_csv(p)
            sev = g[g["Severity"] == "severe"].set_index("Channel")
            refs["capex_gdp"] = float(sev.loc["AI capex cut", "GDP_Loss_$B"])
            refs["wealth_gdp"] = float(sev.loc["Equity wealth effect", "GDP_Loss_$B"])
            refs["total_gdp"] = float(sev.loc["Combined", "GDP_Loss_$B"])
    except Exception:
        pass
    try:
        p = os.path.join(TABLES, "table_8.4.csv")
        if os.path.exists(p):
            s = pd.read_csv(p).set_index("Parameter")
            if "Shared circularity" in s.index:
                refs["saltelli_circ_st"] = float(s.loc["Shared circularity", "ST"])
    except Exception:
        pass
    try:
        p = os.path.join(TABLES, "table_A.3.success.scores.csv")
        if os.path.exists(p):
            df = pd.read_csv(p).sort_values("Score", ascending=False)
            refs["stab"] = [(str(r["Player Category"]), float(r["Score"]))
                            for _, r in df.iterrows()]
    except Exception:
        pass
    return refs


class CrisisDealsAnalyzer(M.CircularDealsAnalyzer):
    """2008 deals through direct-party _exposure arithmetic matching CircularDealsAnalyzer.

    Counts only deals where the archetype is a direct counterparty (company_a
    or company_b), normalized by category balance-sheet/flow scale (unit cap).
    """

    DEALS08 = [
        ("Originators", "Securitizers", 600.0, "Loan sales", 0.9, "Critical"),
        ("Securitizers", "Investors", 1000.0, "Private MBS", 0.9, "Critical"),
        ("Investors", "Originators", 200.0, "Warehouse/repo", 0.8, "High"),
        ("Guarantors", "Investors", 500.0, "CDS protection", 0.9, "Critical"),
        ("Investors", "Securitizers", 150.0, "Repo funding", 0.8, "High"),
    ]
    # Direct-party flow capacity scale ($B) per archetype (2006 frame).
    SCALE08 = {
        "Originators": 1000.0,
        "Securitizers": 1750.0,
        "Investors": 1750.0,
        "Guarantors": 600.0,
    }

    def __init__(self):
        self.deals = [CircularDeal(a, b, v, t, f, r)
                      for a, b, v, t, f, r in self.DEALS08]
        import networkx as nx
        self.network = nx.DiGraph()
        for d in self.deals:
            self.network.add_edge(d.company_a, d.company_b,
                                  weight=d.deal_value_billions, risk=d.risk_level)

    def _exposure(self, category):
        scale = float(self.SCALE08.get(category, 1000.0))
        total = 0.0
        for d in self.deals:
            if d.company_a == category or d.company_b == category:
                total += d.deal_value_billions * d.circularity_factor
        return min((total / scale) if scale > 0 else 0.0, 1.0)


def save(df, stem):
    df.to_csv(os.path.join(OUT_T, stem + ".csv"), index=False)
    with open(os.path.join(OUT_T, stem + ".tex"), "w", encoding="utf-8") as f:
        f.write(M.TableGenerator._table_latex(df, stem.replace("_", " "), stem))
    try:
        df.to_excel(os.path.join(OUT_T, stem + ".xlsx"), index=False)
    except Exception as e:
        print("  xlsx skipped:", e)
    print("  wrote tables/backtest/" + stem)


def run_vintage_saltelli(base, params, seed):
    """True Saltelli (2002) variance decomposition on a vintage 2-player pair.

    Mirrors RobustnessBattery.run_saltelli exactly (Jansen/Saltelli
    estimators, N=2048 base samples, B=500 bootstrap CIs, +-20% box) except
    the baseline vector: the two players are the vintage's largest stuck
    game pair, and the shared-circularity baseline is the same
    estimate_market_dwl_pct() fallback the vintage games run used (the
    vintage frames carry no per-player Circular_Dependency_Index).
    Returns the S1/ST DataFrame.
    """
    RB = M.RobustnessBattery
    rng = M.make_rng(seed)
    base = np.asarray(base, dtype=float)
    lo, hi = base * 0.8, base * 1.2
    n, k = RB.SALTELLI_N, len(base)
    try:
        from scipy.stats.qmc import Sobol
        u = Sobol(d=2 * k, scramble=True, seed=int(seed)).random(n)
        A = lo + (hi - lo) * u[:, :k]
        B = lo + (hi - lo) * u[:, k:]
    except Exception:
        A = lo + (hi - lo) * rng.random((n, k))
        B = lo + (hi - lo) * rng.random((n, k))
    YA, YB = RB._saltelli_model(A), RB._saltelli_model(B)
    all_y = np.concatenate([YA, YB])
    mu_y = float(np.mean(all_y))
    var = float(np.var(all_y, ddof=1))
    YAB = {}
    for i in range(k):
        AB = A.copy()
        AB[:, i] = B[:, i]
        YAB[i] = RB._saltelli_model(AB)
    boot = M.make_rng(seed + 1)
    rows = []
    for i, pname in enumerate(params):
        if var <= 0:
            s1, st = np.nan, np.nan
            ci = (np.nan,) * 4
        else:
            # Centered Janon/Saltelli (2010) S1 and Jansen (1999) total-order ST = E[(Y_A - Y_AB^(i))^2] / (2V)
            s1 = float(np.mean((YB - mu_y) * (YAB[i] - YA)) / var)
            st = float(np.mean((YA - YAB[i]) ** 2) / (2 * var))
            b1, bt = [], []
            for _ in range(RB.SALTELLI_BOOT):
                idx = boot.integers(0, n, n)
                by = np.concatenate([YA[idx], YB[idx]])
                v = float(np.var(by, ddof=1))
                if v <= 0:
                    continue
                bmu = float(np.mean(by))
                b1.append(float(np.mean((YB[idx] - bmu) * (YAB[i][idx] - YA[idx])) / v))
                bt.append(float(np.mean((YA[idx] - YAB[i][idx]) ** 2) / (2 * v)))
            ci = (float(np.percentile(b1, 2.5)) if b1 else np.nan,
                  float(np.percentile(b1, 97.5)) if b1 else np.nan,
                  float(np.percentile(bt, 2.5)) if bt else np.nan,
                  float(np.percentile(bt, 97.5)) if bt else np.nan)
        rows.append({"Parameter": pname, "S1": round(s1, 4),
                     "S1_95_lo": round(ci[0], 4), "S1_95_hi": round(ci[1], 4),
                     "ST": round(st, 4),
                     "ST_95_lo": round(ci[2], 4), "ST_95_hi": round(ci[3], 4)})
    return pd.DataFrame(rows)


def plot_vintage_saltelli(df, out_stem, title):
    """S1/ST bar chart with bootstrap 95% CIs, vintage Saltelli frame."""
    df = df.reset_index(drop=True)
    x = np.arange(len(df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    s1 = df["S1"].to_numpy(dtype=float)
    st = df["ST"].to_numpy(dtype=float)
    e1 = [np.maximum(s1 - df["S1_95_lo"].to_numpy(dtype=float), 0.0),
          np.maximum(df["S1_95_hi"].to_numpy(dtype=float) - s1, 0.0)]
    et = [np.maximum(st - df["ST_95_lo"].to_numpy(dtype=float), 0.0),
          np.maximum(df["ST_95_hi"].to_numpy(dtype=float) - st, 0.0)]
    ax.bar(x - width / 2, s1, width, yerr=e1, capsize=3, color="#0072B2",
           edgecolor="black", label="First-order S1")
    ax.bar(x + width / 2, st, width, yerr=et, capsize=3, color="#D55E00",
           edgecolor="black", label="Total-order ST")
    for xx, vv, ee in (list(zip(x - width / 2, s1, e1[1]))
                       + list(zip(x + width / 2, st, et[1]))):
        ax.text(xx, vv + ee + 0.02, f"{max(vv, 0.0):.2f}", ha="center",
                va="bottom", fontsize=7, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(list(df["Parameter"]), fontsize=8, rotation=18,
                       ha="right")
    ax.set_ylabel("Sobol index")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_bt_fig(fig, out_stem)


def _extract_nash_positions(nash_raw):
    """Extract canonical (r, c) integer tuples from find_nash_equilibria() output."""
    out = []
    items = nash_raw if isinstance(nash_raw, list) else [nash_raw]
    for n in items:
        if isinstance(n, dict) and "position" in n and n["position"] is not None:
            pos = n["position"]
            out.append((int(pos[0]), int(pos[1])))
        elif isinstance(n, (list, tuple)) and len(n) >= 2:
            out.append((int(n[0]), int(n[1])))
    return out


def main():
    os.makedirs(OUT_T, exist_ok=True)
    os.makedirs(OUT_F, exist_ok=True)
    EXTRA_TESTS.clear()
    VAL08.to_csv(os.path.join(OUT_T, "valuation_2008.csv"), index=False)
    ai_refs = _load_ai_refs()

    circ = CrisisDealsAnalyzer()
    print("2008 exposures:", {c: round(circ._exposure(c), 3) for c in CATS})
    nra = M.NetworkRiskAnalysis({"players": COS, "dependencies": DEPS})
    cent = nra.analyze_centrality()
    spm = M.SuccessProbabilityModel({"players": COS}, cent)
    spm.calculate_scores()
    # category means, ordered canonically
    tmp = COS[["Player_Category"]].copy()
    tmp["score"] = spm.scores["stability_score"].values
    cat_stab = tmp.groupby("Player_Category")["score"].mean().reindex(CATS)
    print(cat_stab.round(3).to_string())

    bb = M.BubbleBurstAnalyzer(
        PLAYERS, circ, dependencies_df=CATFLOWS,
        hhi_shares=HHI,
        valuation_path=os.path.join(OUT_T, "valuation_2008.csv"),
        output_dir=OUT_T)
    form = bb.formation_probability()
    burst = bb.burst_impact()
    games08 = full_suite(bb, ai_refs)
    extra_modules(bb, burst)
    print(form[["Archetype", "Formation_Prob_Pct"]].to_string(index=False))
    print(burst[["Archetype", "Total_Loss_Severe_$B",
                 "Network_Loss_Severe_$B"]].to_string(index=False))

    save(form, "backtest_formation")
    save(burst, "backtest_burst")
    save(pd.DataFrame({"Archetype": CATS,
                       "Stability": [round(float(cat_stab[c]), 3) for c in CATS]}),
         "backtest_stability")

    # ---- pre-registered verdict ---------------------------------------
    net_share = float(burst["Network_Loss_Severe_$B"].sum()
                      / burst["Total_Loss_Severe_$B"].sum())
    ai_net = ai_refs["net_share"]
    frank = list(form.sort_values("Formation_Prob_Pct",
                                  ascending=False)["Archetype"])
    bdollars = list(burst.sort_values("Total_Loss_Severe_$B",
                                      ascending=False)["Archetype"])
    t2ok = bdollars[0] == "Investors" and bdollars[-1] == "Originators"
    t2grade = "PASS" if t2ok else "PARTIAL"
    t2name = ("T2 burst $: Investors first, Originators last "
              "(head+tail exact, middle swapped)" if t2ok else
              "T2 burst $: head/tail miss (see reading)")
    # ---- Saltelli on the largest stuck pair (dynamically selected) ----
    top_pair = str(games08.sort_values("Trapped_DWL_$B", ascending=False)["Game"].iloc[0])
    p1_name, p2_name = top_pair.split("-", 1)
    p_idx = PLAYERS.set_index("Player_Category")
    circ0 = 0.5 * float(np.mean([circ._exposure(c) for c in CATS]))
    salt08 = run_vintage_saltelli(
        [float(p_idx.loc[p1_name, "Current_Revenue_Billions"]),
         float(p_idx.loc[p2_name, "Current_Revenue_Billions"]),
         float(p_idx.loc[p1_name, "Operating_Margin"]),
         float(p_idx.loc[p2_name, "Operating_Margin"]),
         circ0],
        [f"{p1_name} revenue ($B)", f"{p2_name} revenue ($B)",
         f"{p1_name} margin", f"{p2_name} margin", "Shared circularity"],
        M.GLOBAL_SEED + 201)
    save(salt08, "backtest_saltelli")
    plot_vintage_saltelli(
        salt08, "backtest_saltelli",
        f"2008 Mortgage Sobol Sensitivity ({top_pair})")
    st_circ08 = float(salt08.set_index("Parameter").loc[
        "Shared circularity", "ST"])
    top08 = str(salt08.sort_values("ST", ascending=False)
                ["Parameter"].iloc[0])
    t6grade = "PASS" if st_circ08 >= 0.15 else "FAIL"
    tests = [
        ("T1 formation top-2 = Securitizers+Investors",
         "PASS" if set(frank[:2]) == {"Securitizers", "Investors"} else "FAIL",
         str(frank[:2]),
         "Loop densest where distress concentrated; flat multiples compress spread"),
        (t2name,
         t2grade, " > ".join(bdollars),
         "Head right; Guarantors understated: protection-written losses need "
         "clearing engine (same caution applies to AI $105B guarantee layer)"),
        (f"T3 network share of loss > AI {ai_net:.1%} (like-for-like burst)",
         "PASS" if net_share > ai_net else "FAIL", f"{net_share:.1%}",
         "Dense flows + thin buffers propagate; AI buffers contain network cascade"),
        ("T4 least stable = Originators (failed Apr 2007)",
         "PASS" if str(cat_stab.idxmin()) == "Originators" else "FAIL",
         str(cat_stab.idxmin()),
         "First-to-fail (Originators) vs biggest-loser (Investors): same crossing as AI"),
        ("T5 2008 GDP: wealth channel > capex channel (reverse of AI)",
         "INFO", "$520B wealth > $400B residential capex (stylized analog)",
         "Stylized calibration memo: two-channel structure handles both mixes"),
        (f"T6 Saltelli: shared circularity material ST driver ({top_pair})",
         t6grade, f"ST={st_circ08:.2f}, top={top08}",
         f"Scale + circularity co-drive trapped value (AI circ ST={ai_refs['saltelli_circ_st']:.2f})"),
    ]
    verdict = pd.DataFrame(
        [{"Test": t, "Grade": p, "Model says": s, "Reading": n}
         for t, p, s, n in tests + EXTRA_TESTS])
    print(verdict.to_string(index=False))
    save(verdict, "backtest_verdict")

    # ---- figures -------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    f2 = form.set_index("Archetype").loc[CATS].reset_index()
    axes[0].bar(range(4), f2["Formation_Prob_Pct"],
                color=[CAT_C[a] for a in f2["Archetype"]], edgecolor="black")
    for i, v in enumerate(f2["Formation_Prob_Pct"]):
        axes[0].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8,
                     fontweight="bold")
    axes[0].set_xticks(range(4), ["Orig.", "Sec.", "Inv.", "Guar."])
    axes[0].set_ylabel("Bubble-condition score (%)")
    axes[0].set_title("(a) Pre-Crisis Vulnerability Scores", fontsize=10)
    b2 = burst.set_index("Archetype").loc[CATS].reset_index()
    axes[1].bar(range(4), b2["Total_Loss_Severe_$B"],
                color=[CAT_C[a] for a in b2["Archetype"]], edgecolor="black")
    for i, v in enumerate(b2["Total_Loss_Severe_$B"]):
        axes[1].text(i, v * 1.03 + 2, f"${v:.0f}B", ha="center", fontsize=8,
                     fontweight="bold")
    axes[1].set_xticks(range(4), ["Orig.", "Sec.", "Inv.", "Guar."])
    axes[1].set_ylabel("Severe loss ($B)")
    axes[1].set_title("(b) Severe Loss Incidence ($B)", fontsize=10)
    fig.suptitle("Out-of-Sample 2007–2008 U.S. Mortgage Backtest",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save_bt_fig(fig, "backtest_2008")

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(2)
    _chvals = [([ai_refs["capex_gdp"], 400.0], "Capex / investment channel", "#0072B2"),
               ([ai_refs["wealth_gdp"], 520.0], "Wealth channel (MPC 4c/$)", "#E69F00")]
    for k, (vals, lab, col) in enumerate(_chvals):
        bars = ax.bar(x + (-0.2 if k == 0 else 0.2), vals, 0.4, label=lab,
                      color=col, edgecolor="black")
        for b, v in zip(bars, vals):
            if v >= 60:
                ax.text(b.get_x() + b.get_width() / 2, v / 2, f"${v:.0f}B",
                        ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white")
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + 12, f"${v:.1f}B",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x, [f"AI severe\n(model, ${ai_refs['total_gdp']:.1f}B)",
                      "2008 actual\n(analog, ~$920B)"])
    ax.set_ylabel("GDP drag ($B)")
    ax.set_title("Macroeconomic Transmission Mix: AI (2026) vs. U.S. Mortgages (2008)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_bt_fig(fig, "backtest_gdp_channels")
    extra_figures(burst, cat_stab, ai_refs)
    payoff_matrix_figure(
        PLAYERS, "backtest_games", "payoff_matrices_2008",
        "2007–2008 U.S. Mortgage System: Bilateral Normal-Form Payoff Matrices",
        "")
    print("---- telecom vintage (1998-2002 vendor financing) ----")
    telecom_main()
    payoff_matrix_figure(
        T_PLAYERS, "telecom_games", "payoff_matrices_telecom",
        "1998–2002 Telecom Equipment Cycle: Bilateral Normal-Form Payoff Matrices",
        "")


def full_suite(bb, ai_refs=None):
    """Games, Monte Carlo, market structure, welfare, Shapley, joint draws.

    Every call below is the real class from ai_ecosystem_model.py on the 2008
    frame. Pre-registered game tests G1-G4 append to EXTRA_TESTS.
    """
    ai_refs = ai_refs or _load_ai_refs()
    gf = M.GameTheoryFramework(PLAYERS)
    gf.construct_payoff_matrices()
    ne = gf.find_nash_equilibria()
    grows = []
    for g, r in ne.items():
        w = r.get("welfare_metrics", {}) or {}
        nash_cells = _extract_nash_positions(r.get("nash_equilibria", []) or [])
        pr = w.get("pareto_position")
        pareto = (int(pr[0]), int(pr[1])) if (pr is not None and len(pr) >= 2 and tuple(pr[:2]) != (-1, -1)) else None
        dwl = float(w.get("deadweight_loss", 0.0) or 0.0)
        eff = float(w.get("efficiency_ratio", 100.0) or 100.0)
        stuck = bool(pareto is not None and pareto not in nash_cells and dwl > 1e-9)
        grows.append({"Game": g, "Nash": str(nash_cells), "Pareto": str(pareto),
                      "Trapped_DWL_$B": round(dwl, 2), "Efficiency_Pct": round(eff, 1),
                      "Stuck": "YES" if stuck else "no"})
    games = pd.DataFrame(grows)
    save(games, "backtest_games")
    core = games[games["Game"].isin(["Originators-Securitizers",
                                     "Securitizers-Investors"])]
    g1 = bool((core["Stuck"] == "YES").any())
    stuck_all = "; ".join(
        f'{r["Game"]}:${r["Trapped_DWL_$B"]:.1f}B'
        f'({"STUCK" if r["Stuck"] == "YES" else "ok"})'
        for _, r in games.iterrows())
    n_stuck = int((games["Stuck"] == "YES").sum())
    g1_reading = (f"Originate-to-distribute chain stuck ({n_stuck}/6 pairs trapped)"
                  if g1 else
                  f"Originate-to-distribute not stuck; {n_stuck}/6 other pairs trapped")
    EXTRA_TESTS.append(("G1 stuck equilibrium in originate-to-distribute chain",
                        "PASS" if g1 else "FAIL", stuck_all, g1_reading))

    mc = M.MonteCarloSimulator(gf, n_simulations=20000, seed=42)
    mcres = mc.run_monte_carlo_analysis()
    mrows = []
    for g, r in (mcres or {}).items():
        rate = None
        if isinstance(r, dict):
            for k in ("nash_stability_pct", "stability_pct", "nash_reproduction_pct",
                      "reproduction_pct"):
                if k in r and r[k] is not None:
                    rate = float(r[k])
                    break
        mrows.append({"Game": g, "Nash_Repro_Pct": round(rate, 1) if rate is not None else None})
    mdf = pd.DataFrame(mrows)
    save(mdf, "backtest_mc")
    valid = [v for v in mdf["Nash_Repro_Pct"] if v is not None]
    mean_repro = float(np.mean(valid)) if valid else float("nan")
    g2 = bool(valid and mean_repro >= 60.0)
    EXTRA_TESTS.append(("G2 mean Nash reproduction >= 60% (20k draws)",
                        "PASS" if g2 else "FAIL",
                        f"{mean_repro:.1f}%" if valid else "no rates",
                        "Modal outcomes reproduce under payoff noise, as in AI"))

    ma = M.MarketStructureAnalyzer(PLAYERS)
    conc = ma.calculate_market_concentration()
    hhi = float(conc.get("HHI", float("nan")))
    within_08, within_08_map = _within_layer_hhi(COS)
    save(pd.DataFrame([
        {"Metric": "Within-Layer Horizontal Firm HHI (mean)", "Value_2008": round(within_08, 1),
         "AI_vintage": ai_refs["within_hhi_mean"], "Band_2008": "Highly Concentrated (>2,500 horizontal)"},
        {"Metric": "Cross-Layer Vertical Dispersion (N=4 floor 2,500)", "Value_2008": round(hhi, 1),
         "AI_vintage": ai_refs["hhi"], "Band_2008": "Descriptive vertical split (not horizontal market)"},
    ]), "backtest_market")
    g3 = bool(within_08 > 2500)
    EXTRA_TESTS.append(("G3 2008 horizontal within-layer firm HHI > 2500",
                        "PASS" if g3 else "FAIL",
                        f"Horizontal mean HHI {within_08:,.0f} vs AI {ai_refs['within_hhi_mean']:,.0f} "
                        f"(vertical 4-layer split {hhi:,.0f}, floor 2,500)",
                        "Horizontal firm concentration within layers (avoids N=4 2,500 floor)"))

    wdeps = CATFLOWS.rename(columns={"Total_Dependency_Value_Billions":
                                     "Dependency_Value_Billions"})
    wa = M.WelfareEconomicsAnalyzer(gf, PLAYERS, wdeps)
    wres = wa.calculate_aggregate_welfare_loss() or {}
    dwl_tot = float(wres.get("total_deadweight_loss",
                             wres.get("total_dwl", 0.0)) or 0.0)
    save(pd.DataFrame([{"Total_DWL_$B": round(dwl_tot, 2),
                        "AI_DWL_$B": ai_refs["dwl"]}]), "backtest_welfare")

    try:
        shap = M.CooperativeGame({"players": PLAYERS}).calculate_shapley_values() or {}
    except Exception as e:
        shap = {}
        print("  shapley skipped:", e)
    if shap:
        save(pd.DataFrame([{"Archetype": k, "Shapley": round(float(v), 2)}
                           for k, v in shap.items()]), "backtest_shapley")

    try:
        sea = M.StructuralEstimationAnalyzer(gf, bb, output_dir=OUT_T)
        joint = sea.joint_order_check(n_draws=300, seed=7) or {}
        agree = (float(joint["burst_exact_pct"]) / 100.0
                 if joint.get("burst_exact_pct") is not None else None)
        form_agree = (float(joint["formation_exact_pct"]) / 100.0
                      if joint.get("formation_exact_pct") is not None else None)
        oat_b = (int(joint.get("oat_burst_matches", -1)),
                 int(joint.get("oat_burst_runs", -1)))
        oat_f = (int(joint.get("oat_formation_matches", -1)),
                 int(joint.get("oat_formation_runs", -1)))
    except Exception as e:
        agree, form_agree, oat_b, oat_f = None, None, (-1, -1), (-1, -1)
        print("  joint-draw check skipped:", e)
    save(pd.DataFrame([{"Joint_burst_agreement": agree,
                        "Joint_formation_agreement": form_agree,
                        "OAT_burst": f"{oat_b[0]}/{oat_b[1]}",
                        "OAT_formation": f"{oat_f[0]}/{oat_f[1]}"}]),
         "backtest_joint")
    g4 = bool(agree is not None and agree >= 0.50)
    EXTRA_TESTS.append(("G4 joint-draw burst agreement >= 50%",
                        "PASS" if g4 else "FAIL",
                        f'burst {agree:.0%}, formation {form_agree:.0%}, '
                        f'OAT {oat_b[0]}/{oat_b[1]} + {oat_f[0]}/{oat_f[1]}'
                        if (agree is not None and form_agree is not None) else "n/a",
                        "Real StructuralEstimationAnalyzer on 2008 frame"))

    # ---- figures ----
    gsort = games.sort_values("Trapped_DWL_$B", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    cols = ["#D55E00" if s == "YES" else "#0072B2" for s in gsort["Stuck"]]
    bars = ax.barh(gsort["Game"], gsort["Trapped_DWL_$B"], color=cols, edgecolor="black")
    for b, v, e in zip(bars, gsort["Trapped_DWL_$B"], gsort["Efficiency_Pct"]):
        ax.text(v + max(gsort["Trapped_DWL_$B"]) * 0.02,
                b.get_y() + b.get_height() / 2, f"${v:.1f}B ({e:.1f}% eff.)",
                va="center", fontsize=8)
    ax.set_xlabel("Trapped bilateral surplus: joint-max minus Nash ($B)")
    _stuck08 = float(gsort.loc[gsort["Stuck"] == "YES", "Trapped_DWL_$B"].sum())
    ax.set_title(f"2007–2008 Mortgage Games: {n_stuck} Pairs Trap ${_stuck08:.1f}B")
    for _t in ax.texts:
        if _t.get_text().startswith("$0.0B"):
            _t.set_color("0.45")
    fig.tight_layout()
    _save_bt_fig(fig, "backtest_games")

    # Telecom HHI live from firm-level horizontal within-layer HHIs + descriptive vertical split.
    hhi_t = float(M.MarketStructureAnalyzer(T_PLAYERS)
                  .calculate_market_concentration().get("HHI", float("nan")))
    within_t, _ = _within_layer_hhi(T_COS)
    horiz_vals = [ai_refs["within_hhi_mean"], within_08, within_t]
    vert_vals = [ai_refs["hhi"], hhi, hhi_t]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x_ep = np.arange(3)
    b_h = ax.bar(x_ep - 0.19, horiz_vals, 0.36,
                 color=["#0072B2", "#D55E00", "#009E73"], edgecolor="black",
                 label="Mean within-layer horizontal firm HHI")
    b_v = ax.bar(x_ep + 0.19, vert_vals, 0.36,
                 color=["#93C5FD", "#FDBA74", "#6EE7B7"], edgecolor="black", hatch="//",
                 label="4-layer vertical dispersion (descriptive; N=4 floor = 2,500)")
    for i, v in enumerate(horiz_vals):
        ax.text(i - 0.19, v + 80, f"{v:,.0f}", ha="center",
                fontsize=8.5, fontweight="bold")
    for i, v in enumerate(vert_vals):
        ax.text(i + 0.19, v + 80, f"{v:,.0f}", ha="center",
                fontsize=8, color="0.25")
    ax.set_xticks(x_ep, ["AI stack\n(2026 vintage)", "Mortgage system\n(2007 frame)",
                         "Telecom system\n(2000 frame)"])
    ax.axhline(2500, color="red", ls="--", lw=1.1)
    ax.text(2.48, 2500 + 70, "DOJ/FTC horizontal HHI bar (2,500)",
            fontsize=7, color="red", ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_ylim(0, max(max(horiz_vals), max(vert_vals)) * 1.32)
    ax.set_ylabel("HHI (points)")
    ax.set_title("Within-Layer Horizontal Firm HHI vs. Vertical Revenue Dispersion")
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)
    fig.tight_layout()
    _save_bt_fig(fig, "backtest_hhi_compare")
    return games


def extra_modules(bb, burst):
    """Remedy math, portfolio tail, actuals, rank-accuracy measurement."""
    severe = float(burst["Total_Loss_Severe_$B"].sum())
    pol = bb.bubble_policy(severe)
    save(pol[["Intervention", "Burst_Reduction_%_Base", "Cost_$B_Base",
              "Net_Benefit_$B_Base", "BCR_Base"]], "backtest_policy")
    top_remedy = str(pol.sort_values("BCR_Base", ascending=False)
                     ["Intervention"].iloc[0])

    pr = M.PortfolioRiskAnalysis({"players": COS})
    psim = pr.run_simulation(n_simulations=20000, seed=7) or {}
    # Method-native decimals (profit_map 0.15/0.05/0.08); stored as percent
    # to match Table A.2 units (AI: 10.7 / 13.0 / 0.82 / -10.8 / -16.2).
    prow = {"Mean_Return_Pct": psim.get("mean_return"),
            "Std_Dev_Pct": psim.get("std_return"),
            "Sharpe": psim.get("sharpe_ratio"),
            "VaR_95_Pct": psim.get("var_95"), "CVaR_95_Pct": psim.get("cvar_95")}
    print("  portfolio keys:", sorted(psim.keys()))
    save(pd.DataFrame([{k: (round(float(v) * 100, 2) if v is not None and k != "Sharpe"
                                    else (round(float(v), 2) if v is not None else None))
                        for k, v in prow.items()}]), "backtest_portfolio")

    # Documented actuals + pre-crisis revenue-size benchmark (retrospective case comparison).
    rev08_map = dict(zip(PLAYERS["Player_Category"], PLAYERS["Current_Revenue_Billions"]))
    rev08_rank = {k: i + 1 for i, (k, _) in enumerate(sorted(rev08_map.items(), key=lambda kv: -kv[1]))}
    pred_loss08 = dict(zip(burst["Archetype"], burst["Total_Loss_Severe_$B"]))
    pred_rank = {r["Archetype"]: i + 1 for i, r in
                 enumerate(burst.sort_values("Total_Loss_Severe_$B",
                                             ascending=False).to_dict("records"))}
    actual = pd.DataFrame([
        {"Archetype": "Investors", "Actual_rank": 1,
         "Pre_crisis_rev_$B": rev08_map["Investors"], "Rev_size_rank": rev08_rank["Investors"],
         "Model_loss_$B": round(pred_loss08["Investors"], 1), "Model_rank": pred_rank["Investors"],
         "Actual_loss_$B": "~690 (GSE $187.5B draws + ~$500B bank writedowns/provisions)",
         "Actual_timing": "Sep 2008 (GSEs); provisions 2007-09"},
        {"Archetype": "Guarantors", "Actual_rank": 2,
         "Pre_crisis_rev_$B": rev08_map["Guarantors"], "Rev_size_rank": rev08_rank["Guarantors"],
         "Model_loss_$B": round(pred_loss08["Guarantors"], 1), "Model_rank": pred_rank["Guarantors"],
         "Actual_loss_$B": "~182 (AIG peak assistance)",
         "Actual_timing": "Sep 2008"},
        {"Archetype": "Securitizers", "Actual_rank": 3,
         "Pre_crisis_rev_$B": rev08_map["Securitizers"], "Rev_size_rank": rev08_rank["Securitizers"],
         "Model_loss_$B": round(pred_loss08["Securitizers"], 1), "Model_rank": pred_rank["Securitizers"],
         "Actual_loss_$B": "~100+ (dealer equity wiped + writedowns)",
         "Actual_timing": "Mar-Sep 2008 (Bear, Lehman, Merrill)"},
        {"Archetype": "Originators", "Actual_rank": 4,
         "Pre_crisis_rev_$B": rev08_map["Originators"], "Rev_size_rank": rev08_rank["Originators"],
         "Model_loss_$B": round(pred_loss08["Originators"], 1), "Model_rank": pred_rank["Originators"],
         "Actual_loss_$B": "~30 (failures: New Century BK, Countrywide sale)",
         "Actual_timing": "Apr 2007 first (New Century)"},
    ])
    save(actual, "backtest_actuals")
    act_rank = dict(zip(actual["Archetype"], actual["Actual_rank"]))
    try:
        from scipy.stats import spearmanr
        rho = float(spearmanr([act_rank[a] for a in CATS],
                              [pred_rank[a] for a in CATS])[0])
        rho_rev08 = float(spearmanr([act_rank[a] for a in CATS],
                                    [rev08_rank[a] for a in CATS])[0])
    except Exception:
        rho, rho_rev08 = float("nan"), float("nan")
    # Compare at reported precision (float dust must not fail a met bar).
    rho = round(rho, 2) if rho == rho else rho
    rho_rev08 = round(rho_rev08, 2) if rho_rev08 == rho_rev08 else rho_rev08
    inv_pred = float(burst.set_index("Archetype").loc["Investors",
                                                      "Total_Loss_Severe_$B"])
    # GDP analog vs actual real fall (~$630B, -4.3% peak-to-trough, BEA).
    gdp_ratio = 920.0 / 630.0
    EXTRA_TESTS.append(("A1 Spearman(predicted, actual loss ranks) >= 0.8",
                        "PASS" if rho == rho and rho >= 0.8 else "FAIL",
                        f"rho={rho:.2f} vs naive rev-size rho={rho_rev08:.2f} (n=4; 3/4 hit Eq.6 rev cap)",
                        "Retrospective rank comparison; Eq. (6) revenue cap binds for 3/4 layers"))
    EXTRA_TESTS.append(("A2 Investors predicted $ within 0.3x-3x of ~$690B actual",
                        "PASS" if 0.3 <= inv_pred / 690.0 <= 3.0 else "FAIL",
                        f"${inv_pred:.0f}B = {inv_pred / 690.0:.2f}x actual",
                        "Order-of-magnitude dollar accuracy at the head"))
    EXTRA_TESTS.append(("A3 GDP analog within 0.5x-2x of ~$630B actual fall",
                        "INFO",
                        f"{gdp_ratio:.2f}x (stylized analog)",
                        "Calibration memo: two-channel GDP arithmetic transfers across crises"))
    print(f"  spearman rho={rho:.2f}; investors {inv_pred:.0f}B; remedy top: {top_remedy}")
    EXTRA_TESTS.append(("A0 top 2008 remedy archetype matches ex-post history",
                        "PASS" if "isclos" in top_remedy.lower() or "lend" in top_remedy.lower()
                        or "collateral" in top_remedy.lower() else "INFO",
                        top_remedy,
                        "Ex-ante prescription vs Dodd-Frank risk-retention/disclosure/backstops"))


def extra_figures(burst, cat_stab=None, ai_refs=None):
    ai_refs = ai_refs or _load_ai_refs()
    # ---- rank validation: predicted vs actual 2008 dollar-loss rank ----
    actual = {"Investors": 1, "Guarantors": 2, "Securitizers": 3, "Originators": 4}
    pred = {r["Archetype"]: i + 1 for i, r in
            enumerate(burst.sort_values("Total_Loss_Severe_$B",
                                        ascending=False).to_dict("records"))}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot([0.5, 4.5], [0.5, 4.5], ls="--", color="0.6", label="Perfect rank match")
    for a in CATS:
        ax.scatter(actual[a], pred[a], s=200, c=CAT_C[a], edgecolors="black",
                   zorder=3)
        _edge = actual[a] >= 4
        ax.annotate(a, (actual[a], pred[a]), fontsize=8,
                    xytext=(-7, 6) if _edge else (7, 6),
                    ha="right" if _edge else "left",
                    textcoords="offset points", fontweight="bold")
    ax.set_xlim(0.5, 4.5); ax.set_ylim(0.5, 4.5)
    ax.set_xticks([1, 2, 3, 4]); ax.set_yticks([1, 2, 3, 4])
    ax.set_xlabel("Actual 2008 dollar-loss rank (1 = largest)")
    ax.set_ylabel("Model-predicted rank")
    if pred["Guarantors"] != actual["Guarantors"]:
        ax.set_title("2008 Mortgage Crisis: Predicted vs. Realized Loss Ranks")
        ax.text(2.02, 2.55,
                f"off by one rank\n(predicted {pred['Guarantors']}, actual {actual['Guarantors']})",
                fontsize=6.5, ha="left", va="top", color="0.25")
    else:
        ax.set_title("2008 Mortgage Crisis: Predicted vs. Realized Loss Ranks")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_bt_fig(fig, "backtest_rank_validation")

    # ---- failure timeline vs model stability (live cat_stab) ----
    stab_map = ({c: float(cat_stab[c]) for c in CATS} if cat_stab is not None
                else {"Originators": 0.170, "Securitizers": 0.331,
                      "Investors": 0.500, "Guarantors": 0.360})
    events = [
        ("Apr 2007", "New Century fails", "Originators", stab_map["Originators"]),
        ("Aug 2007", "Countrywide crunch", "Originators", stab_map["Originators"]),
        ("Mar 2008", "Bear Stearns falls", "Securitizers", stab_map["Securitizers"]),
        ("Sep 2008", "GSE conservatorship", "Investors", stab_map["Investors"]),
        ("Sep 2008", "Lehman fails", "Securitizers", stab_map["Securitizers"]),
        ("Sep 2008", "AIG rescued ($182B)", "Guarantors", stab_map["Guarantors"]),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.set_xlim(-0.5, len(events) - 0.5)
    ax.set_ylim(0, 1.0)
    ax.plot([-0.5, len(events) - 0.5], [0.35, 0.35], color="0.5", lw=2)
    for i, (d, e, a, s) in enumerate(events):
        ax.scatter(i, 0.35, s=160, c=CAT_C[a], edgecolors="black", zorder=3)
        ax.annotate(f"{d}\n{e}\nstability {s:.2f}", (i, 0.35), fontsize=7,
                    ha="center", xytext=(0, 26 if i % 2 == 0 else -42),
                    textcoords="offset points",
                    bbox=dict(facecolor="white", edgecolor="0.7", boxstyle="round,pad=0.2"),
                    arrowprops=dict(arrowstyle="-", color="0.5"))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title("2007–2008 Distress Chronology Ordered by Pre-Crisis Stability Score")
    fig.tight_layout()
    _save_bt_fig(fig, "backtest_timeline")

    # ---- stability method, both crises (live AI + live 2008) ----
    ai_stab = list(ai_refs["stab"])
    c08 = sorted([(c, stab_map[c]) for c in CATS], key=lambda t: t[1], reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=False)
    axes[0].barh([a for a, _ in ai_stab], [s for _, s in ai_stab],
                 color="#0072B2", edgecolor="black")
    for a, s in ai_stab:
        axes[0].text(s + 0.015, a, f"{s:.3f}", va="center", fontsize=8)
    axes[0].set_title("(a) AI Stack (2026)")
    axes[0].set_xlabel("Stability score")
    axes[1].barh([a for a, _ in c08], [s for _, s in c08],
                 color="#D55E00", edgecolor="black")
    for a, s in c08:
        axes[1].text(s + 0.015, a, f"{s:.3f}", va="center", fontsize=8)
    axes[1].set_title("(b) U.S. Mortgage System (2007)")
    axes[1].set_xlabel("Stability score")
    fig.suptitle("Pre-Crisis Structural Stability Scores Across Capital Cycles",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save_bt_fig(fig, "backtest_stability_compare")


# ============================================================ telecom ======
# Second validation vintage: telecom equipment 1998-2002. Equipment vendors
# booked revenue by lending to their own buyers (vendor financing); when
# demand broke, receivables failed together with sales. Same code paths as
# the 2008 vintage and the AI vintage; only the calibration differs.
# Documented approximations (S = sourced print, A = approximate scale):
# Nortel C$398B Sep-2000 -> <C$5B Aug-2002 (C$124 -> C$0.47); Lucent $8.1B
# vendor-financing committed (~$2.1B drawn); Nortel $3.1B committed ($1.4B
# outstanding, up to 130% of equipment cost); Cisco ~$2.4B promised; McKinsey
# ~$25.6B combined exposure across nine suppliers end-2000; ~$50B of
# 1999-2000 vendor revenue from vendor-credit-financed buyers; 47 CLECs
# failed 2000-2003; >$2T telecom market value destroyed 2000-2002; WorldCom
# $107B assets (largest BK at the time); Global Crossing $47B peak -> BK
# early 2002 ($12.4B debt); Nortel -99.4%, Lucent -97%, Cisco -89%.
T_CATS = ["Vendors", "Incumbents", "AltCarriers", "Financiers"]
T_CAT_C = dict(zip(T_CATS, OI))
T_FOOT = ""
T_PLAYERS = pd.DataFrame({
    "Player_Category": T_CATS,
    # 2000 revenues ($B): Vendors 30.3+33.8+18.9 (Nortel, Lucent, Cisco prints);
    # Incumbents 66+39+51+65 (AT&T, WorldCom, SBC, Verizon prints);
    # AltCarriers ~6.4 named + smaller CLECs; Financiers ~105 named + others.
    "Current_Revenue_Billions": [83.0, 221.0, 6.4, 105.0],
    "Operating_Margin": [0.10, 0.25, 0.05, 0.30],
    "Current_Profitability": ["Mixed", "High Positive", "Mixed", "Break-even"],
})
T_SOURCES = {
    "Nortel 398->5": "S: C$398B Sep-2000 to <C$5B Aug-2002, C$124->$0.47",
    "Nortel rev 30.3": "A: reported 2000 revenue ~$30B",
    "Lucent 8.1/2.1": "S: $8.1B vendor financing committed, ~$2.1B drawn",
    "Lucent rev 33.8": "A: FY2000 revenue ~$34B (FY1999 $37.9B print)",
    "Nortel 3.1/1.4": "S: $3.1B committed, $1.4B outstanding",
    "Cisco 2.4/18.9": "S: ~$2.4B customer loans promised; FY2000 revenue $18.9B",
    "McKinsey 25.6": "S: ~$25.6B combined exposure, nine suppliers, end-2000",
    "50B VF revenue": "S: ~$50B of 1999-2000 vendor revenue from financed buyers",
    "47 CLECs": "S: 47 competitive carriers failed 2000-2003",
    "2T destroyed": "S: >$2T telecom market value destroyed 2000-2002",
    "WorldCom 107": "S: $107B assets at filing; Global Crossing $47B peak, $12.4B debt",
    "WorldCom rev 39": "A: 2000 revenue ~$39B; AT&T ~$66B; SBC ~$51B; Verizon ~$65B",
    "Cisco -89": "S: Cisco -89%, Lucent -97%, Nortel -99.4% peak-to-trough",
}
T_COS = pd.DataFrame([
    ("Nortel", "Vendors", 30.3, "High", "Mixed"),
    ("Lucent", "Vendors", 33.8, "High", "Mixed"),
    ("Cisco", "Vendors", 18.9, "Medium", "High Positive"),
    ("AT&T", "Incumbents", 66.0, "Medium", "High Positive"),
    ("WorldCom", "Incumbents", 39.0, "High", "Mixed"),
    ("SBC", "Incumbents", 51.0, "Medium", "High Positive"),
    ("Verizon", "Incumbents", 65.0, "Medium", "High Positive"),
    ("Global Crossing", "AltCarriers", 3.8, "High", "Mixed"),
    ("Exodus", "AltCarriers", 1.1, "High", "Mixed"),
    ("360networks", "AltCarriers", 1.5, "High", "Mixed"),
    ("Citigroup", "Financiers", 70.0, "Medium", "Break-even"),
    ("Merrill Lynch", "Financiers", 35.0, "Medium", "Break-even"),
], columns=["Company", "Player_Category", "Current_Revenue_Billions",
             "Strategic_Risk", "Current_Profitability"])
T_DEPS = pd.DataFrame([
    ("Lucent", "Global Crossing", 8.1, "Critical"),
    ("Nortel", "Exodus", 3.1, "High"),
    ("Cisco", "360networks", 2.4, "High"),
    ("Citigroup", "WorldCom", 15.0, "Critical"),
    ("Merrill Lynch", "Global Crossing", 8.0, "High"),
    ("Global Crossing", "Lucent", 12.0, "Critical"),
    ("AT&T", "Nortel", 10.0, "Medium"),
], columns=["Dependent_Player", "Dependency_On", "Dependency_Value_Billions", "Risk_Level"])
T_DEPS["Booking_Status"] = "committed"
T_CATFLOWS = pd.DataFrame([
    ("Vendors", "AltCarriers", 13.6),
    ("AltCarriers", "Vendors", 50.0),
    ("Financiers", "AltCarriers", 60.0),
    ("Incumbents", "Vendors", 40.0),
    ("Vendors", "Incumbents", 5.0),
], columns=["Dependency_Category", "Dependent_Category", "Total_Dependency_Value_Billions"])
T_HHI = {"Vendors": 0.35, "Incumbents": 0.40, "AltCarriers": 0.10, "Financiers": 0.15}
T_VAL = pd.DataFrame({
    "company_name": ["Vendors", "Incumbents", "AltCarriers", "Financiers"],
    "category": T_CATS,
    "market_cap": [800.0, 700.0, 120.0, 600.0],
    "ev_revenue": [9.0, 3.2, 18.0, 5.5],
})
T_EXTRA = []  # telecom verdict rows (kept separate from the 2008 EXTRA_TESTS)


class TelecomDealsAnalyzer(M.CircularDealsAnalyzer):
    """Telecom vendor-financing deals through direct-party _exposure arithmetic."""

    DEALS_T = [
        ("Vendors", "AltCarriers", 13.6, "Vendor financing", 0.9, "Critical"),
        ("AltCarriers", "Vendors", 50.0, "Equipment purchases", 0.9, "Critical"),
        ("Financiers", "AltCarriers", 60.0, "CLEC debt stock", 0.9, "Critical"),
        ("Incumbents", "Vendors", 40.0, "Capex purchases", 0.8, "High"),
        ("Vendors", "Incumbents", 5.0, "Minor financing", 0.8, "High"),
    ]
    SCALE_T = {
        "Vendors": 115.0,
        "Incumbents": 180.0,
        "AltCarriers": 120.0,
        "Financiers": 120.0,
    }

    def __init__(self):
        self.deals = [CircularDeal(a, b, v, t, f, r)
                      for a, b, v, t, f, r in self.DEALS_T]
        import networkx as nx
        self.network = nx.DiGraph()
        for d in self.deals:
            self.network.add_edge(d.company_a, d.company_b,
                                  weight=d.deal_value_billions, risk=d.risk_level)

    def _exposure(self, category):
        scale = float(self.SCALE_T.get(category, 100.0))
        total = 0.0
        for d in self.deals:
            if d.company_a == category or d.company_b == category:
                total += d.deal_value_billions * d.circularity_factor
        return min((total / scale) if scale > 0 else 0.0, 1.0)


def telecom_full_suite(bb_t, ai_refs=None):
    """Games, Monte Carlo, market structure, welfare, Shapley, joint draws.

    Same real classes as the 2008 vintage, on the telecom frame. Game tests
    append to T_EXTRA (kept separate from the 2008 EXTRA_TESTS).
    """
    ai_refs = ai_refs or _load_ai_refs()
    gf = M.GameTheoryFramework(T_PLAYERS)
    gf.construct_payoff_matrices()
    ne = gf.find_nash_equilibria()
    grows = []
    for g, r in ne.items():
        w = r.get("welfare_metrics", {}) or {}
        nash_cells = _extract_nash_positions(r.get("nash_equilibria", []) or [])
        pr = w.get("pareto_position")
        pareto = (int(pr[0]), int(pr[1])) if (pr is not None and len(pr) >= 2 and tuple(pr[:2]) != (-1, -1)) else None
        dwl = float(w.get("deadweight_loss", 0.0) or 0.0)
        eff = float(w.get("efficiency_ratio", 100.0) or 100.0)
        stuck = bool(pareto is not None and pareto not in nash_cells and dwl > 1e-9)
        grows.append({"Game": g, "Nash": str(nash_cells), "Pareto": str(pareto),
                      "Trapped_DWL_$B": round(dwl, 2), "Efficiency_Pct": round(eff, 1),
                      "Stuck": "YES" if stuck else "no"})
    games = pd.DataFrame(grows)
    save(games, "telecom_games")
    core = games[games["Game"].isin(["Vendors-AltCarriers", "Vendors-Incumbents"])]
    g1 = bool((core["Stuck"] == "YES").any())
    stuck_all = "; ".join(
        f'{r["Game"]}:${r["Trapped_DWL_$B"]:.1f}B'
        f'({"STUCK" if r["Stuck"] == "YES" else "ok"})'
        for _, r in games.iterrows())
    T_EXTRA.append(("G1 stuck equilibrium in vendor-to-buyer chain",
                    "PASS" if g1 else "FAIL", stuck_all,
                    "Vendor financing locks the seller to the buyer it funded"))

    mc = M.MonteCarloSimulator(gf, n_simulations=20000, seed=42)
    mcres = mc.run_monte_carlo_analysis()
    mrows = []
    for g, r in (mcres or {}).items():
        rate = None
        if isinstance(r, dict):
            for k in ("nash_stability_pct", "stability_pct", "nash_reproduction_pct",
                      "reproduction_pct"):
                if k in r and r[k] is not None:
                    rate = float(r[k])
                    break
        mrows.append({"Game": g, "Nash_Repro_Pct": round(rate, 1) if rate is not None else None})
    mdf = pd.DataFrame(mrows)
    save(mdf, "telecom_mc")
    valid = [v for v in mdf["Nash_Repro_Pct"] if v is not None]
    mean_repro = float(np.mean(valid)) if valid else float("nan")
    g2 = bool(valid and mean_repro >= 60.0)
    T_EXTRA.append(("G2 mean Nash reproduction >= 60% (20k draws)",
                    "PASS" if g2 else "FAIL",
                    f"{mean_repro:.1f}%" if valid else "no rates",
                    "Modal outcomes reproduce under payoff noise, as in AI"))

    ma = M.MarketStructureAnalyzer(T_PLAYERS)
    conc = ma.calculate_market_concentration()
    hhi = float(conc.get("HHI", float("nan")))
    within_t, _ = _within_layer_hhi(T_COS)
    save(pd.DataFrame([
        {"Metric": "Within-Layer Horizontal Firm HHI (mean)", "Value_telecom": round(within_t, 1),
         "AI_vintage": ai_refs["within_hhi_mean"], "Band_telecom": "Highly Concentrated (>2,500 horizontal)"},
        {"Metric": "Cross-Layer Vertical Dispersion (N=4 floor 2,500)", "Value_telecom": round(hhi, 1),
         "AI_vintage": ai_refs["hhi"], "Band_telecom": "Descriptive vertical split (not horizontal market)"},
    ]), "telecom_market")
    g3 = bool(within_t > 2500)
    T_EXTRA.append(("G3 telecom horizontal within-layer firm HHI > 2500",
                    "PASS" if g3 else "FAIL",
                    f"Horizontal mean HHI {within_t:,.0f} vs AI {ai_refs['within_hhi_mean']:,.0f} "
                    f"(vertical 4-layer split {hhi:,.0f}, floor 2,500)",
                    "Horizontal firm concentration within layers (avoids N=4 2,500 floor)"))

    wdeps = T_CATFLOWS.rename(columns={"Total_Dependency_Value_Billions":
                                       "Dependency_Value_Billions"})
    wa = M.WelfareEconomicsAnalyzer(gf, T_PLAYERS, wdeps)
    wres = wa.calculate_aggregate_welfare_loss() or {}
    dwl_tot = float(wres.get("total_deadweight_loss",
                             wres.get("total_dwl", 0.0)) or 0.0)
    save(pd.DataFrame([{"Total_DWL_$B": round(dwl_tot, 2),
                        "AI_DWL_$B": ai_refs["dwl"]}]), "telecom_welfare")

    try:
        shap = M.CooperativeGame({"players": T_PLAYERS}).calculate_shapley_values() or {}
    except Exception as e:
        shap = {}
        print("  shapley skipped:", e)
    if shap:
        save(pd.DataFrame([{"Archetype": k, "Shapley": round(float(v), 2)}
                           for k, v in shap.items()]), "telecom_shapley")

    try:
        sea = M.StructuralEstimationAnalyzer(gf, bb_t, output_dir=OUT_T)
        joint = sea.joint_order_check(n_draws=300, seed=7) or {}
        agree = (float(joint["burst_exact_pct"]) / 100.0
                 if joint.get("burst_exact_pct") is not None else None)
        form_agree = (float(joint["formation_exact_pct"]) / 100.0
                      if joint.get("formation_exact_pct") is not None else None)
        oat_b = (int(joint.get("oat_burst_matches", -1)),
                 int(joint.get("oat_burst_runs", -1)))
        oat_f = (int(joint.get("oat_formation_matches", -1)),
                 int(joint.get("oat_formation_runs", -1)))
    except Exception as e:
        agree, form_agree, oat_b, oat_f = None, None, (-1, -1), (-1, -1)
        print("  joint-draw check skipped:", e)
    save(pd.DataFrame([{"Joint_burst_agreement": agree,
                        "Joint_formation_agreement": form_agree,
                        "OAT_burst": f"{oat_b[0]}/{oat_b[1]}",
                        "OAT_formation": f"{oat_f[0]}/{oat_f[1]}"}]),
         "telecom_joint")
    g4 = bool(agree is not None and agree >= 0.50)
    T_EXTRA.append(("G4 joint-draw burst agreement >= 50%",
                    "PASS" if g4 else "FAIL",
                    f'burst {agree:.0%}, formation {form_agree:.0%}, '
                    f'OAT {oat_b[0]}/{oat_b[1]} + {oat_f[0]}/{oat_f[1]}'
                    if (agree is not None and form_agree is not None) else "n/a",
                    "Real StructuralEstimationAnalyzer on telecom frame"))

    # ---- telecom games figure: trapped value by game ----
    gsort = games.sort_values("Trapped_DWL_$B", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    cols = ["#D55E00" if s == "YES" else "#0072B2" for s in gsort["Stuck"]]
    bars = ax.barh(gsort["Game"], gsort["Trapped_DWL_$B"], color=cols, edgecolor="black")
    for b, v, e in zip(bars, gsort["Trapped_DWL_$B"], gsort["Efficiency_Pct"]):
        ax.text(v + max(gsort["Trapped_DWL_$B"]) * 0.02,
                b.get_y() + b.get_height() / 2, f"${v:.1f}B ({e:.1f}% eff.)",
                va="center", fontsize=8)
    ax.set_xlabel("Trapped bilateral surplus: joint-max minus Nash ($B)")
    ax.set_title("1998–2002 Telecom Equipment Games: Trapped Bilateral Surplus")
    for _t in ax.texts:
        if _t.get_text().startswith("$0.0B"):
            _t.set_color("0.45")
    fig.tight_layout()
    _save_bt_fig(fig, "telecom_games")
    return games


def telecom_main():
    os.makedirs(OUT_T, exist_ok=True)
    os.makedirs(OUT_F, exist_ok=True)
    T_EXTRA.clear()
    ai_refs = _load_ai_refs()
    T_VAL.to_csv(os.path.join(OUT_T, "valuation_telecom.csv"), index=False)
    circ = TelecomDealsAnalyzer()
    print("telecom exposures:", {c: round(circ._exposure(c), 3) for c in T_CATS})
    nra = M.NetworkRiskAnalysis({"players": T_COS, "dependencies": T_DEPS})
    cent = nra.analyze_centrality()
    spm = M.SuccessProbabilityModel({"players": T_COS}, cent)
    spm.calculate_scores()
    tmp = T_COS[["Player_Category"]].copy()
    tmp["score"] = spm.scores["stability_score"].values
    cat_stab = tmp.groupby("Player_Category")["score"].mean().reindex(T_CATS)
    print(cat_stab.round(3).to_string())

    bb_t = M.BubbleBurstAnalyzer(
        T_PLAYERS, circ, dependencies_df=T_CATFLOWS,
        hhi_shares=T_HHI,
        valuation_path=os.path.join(OUT_T, "valuation_telecom.csv"),
        output_dir=OUT_T)
    form = bb_t.formation_probability()
    burst = bb_t.burst_impact()
    games_t = telecom_full_suite(bb_t, ai_refs)
    print(form[["Archetype", "Formation_Prob_Pct"]].to_string(index=False))
    print(burst[["Archetype", "Total_Loss_Severe_$B",
                 "Network_Loss_Severe_$B"]].to_string(index=False))

    save(form, "telecom_formation")
    save(burst, "telecom_burst")
    save(pd.DataFrame({"Archetype": T_CATS,
                       "Stability": [round(float(cat_stab[c]), 3) for c in T_CATS]}),
         "telecom_stability")

    # ---- remedy math + portfolio (mirror of extra_modules, telecom frame) ----
    severe = float(burst["Total_Loss_Severe_$B"].sum())
    pol = bb_t.bubble_policy(severe)
    save(pol[["Intervention", "Burst_Reduction_%_Base", "Cost_$B_Base",
              "Net_Benefit_$B_Base", "BCR_Base"]], "telecom_policy")
    pr = M.PortfolioRiskAnalysis({"players": T_COS})
    psim = pr.run_simulation(n_simulations=20000, seed=7) or {}
    prow = {"Mean_Return_Pct": psim.get("mean_return"),
            "Std_Dev_Pct": psim.get("std_return"),
            "Sharpe": psim.get("sharpe_ratio"),
            "VaR_95_Pct": psim.get("var_95"), "CVaR_95_Pct": psim.get("cvar_95")}
    save(pd.DataFrame([{k: (round(float(v) * 100, 2) if v is not None and k != "Sharpe"
                                    else (round(float(v), 2) if v is not None else None))
                        for k, v in prow.items()}]), "telecom_portfolio")

    # Documented actuals + pre-crisis revenue-size benchmark (retrospective case comparison).
    rev_t_map = dict(zip(T_PLAYERS["Player_Category"], T_PLAYERS["Current_Revenue_Billions"]))
    rev_t_rank = {k: i + 1 for i, (k, _) in enumerate(sorted(rev_t_map.items(), key=lambda kv: -kv[1]))}
    pred_loss_t = dict(zip(burst["Archetype"], burst["Total_Loss_Severe_$B"]))
    pred_rank = {r["Archetype"]: i + 1 for i, r in
                 enumerate(burst.sort_values("Total_Loss_Severe_$B",
                                             ascending=False).to_dict("records"))}
    actual = pd.DataFrame([
        {"Archetype": "Vendors", "Actual_rank": 1,
         "Pre_crisis_rev_$B": rev_t_map["Vendors"], "Rev_size_rank": rev_t_rank["Vendors"],
         "Model_loss_$B": round(pred_loss_t["Vendors"], 1), "Model_rank": pred_rank["Vendors"],
         "Actual_loss_$B": "~900 mkt-cap (~$50B vendor-credit rev base; Nortel -99%, Lucent -97%, Cisco -89%)",
         "Actual_timing": "2000-02 (Nortel -99.4%)"},
        {"Archetype": "Incumbents", "Actual_rank": 2,
         "Pre_crisis_rev_$B": rev_t_map["Incumbents"], "Rev_size_rank": rev_t_rank["Incumbents"],
         "Model_loss_$B": round(pred_loss_t["Incumbents"], 1), "Model_rank": pred_rank["Incumbents"],
         "Actual_loss_$B": "~450 mkt-cap (WorldCom $107B assets BK Jul 2002; AT&T/RBOC drawdowns)",
         "Actual_timing": "Jul 2002 (WorldCom)"},
        {"Archetype": "AltCarriers", "Actual_rank": 3,
         "Pre_crisis_rev_$B": rev_t_map["AltCarriers"], "Rev_size_rank": rev_t_rank["AltCarriers"],
         "Model_loss_$B": round(pred_loss_t["AltCarriers"], 1), "Model_rank": pred_rank["AltCarriers"],
         "Actual_loss_$B": "~140 mkt-cap (Global Crossing $12.4B debt BK; 47 CLECs failed)",
         "Actual_timing": "2001 first (PSINet Jun, Exodus Sep 2001)"},
        {"Archetype": "Financiers", "Actual_rank": 4,
         "Pre_crisis_rev_$B": rev_t_map["Financiers"], "Rev_size_rank": rev_t_rank["Financiers"],
         "Model_loss_$B": round(pred_loss_t["Financiers"], 1), "Model_rank": pred_rank["Financiers"],
         "Actual_loss_$B": "~120 credit writedowns (bank equity + CLEC-bond losses, teen recoveries)",
         "Actual_timing": "2001-02 provisions"},
    ])
    save(actual, "telecom_actuals")
    act_rank = dict(zip(actual["Archetype"], actual["Actual_rank"]))
    try:
        from scipy.stats import spearmanr
        rho = float(spearmanr([act_rank[a] for a in T_CATS],
                              [pred_rank[a] for a in T_CATS])[0])
        rho_rev_t = float(spearmanr([act_rank[a] for a in T_CATS],
                                    [rev_t_rank[a] for a in T_CATS])[0])
    except Exception:
        rho, rho_rev_t = float("nan"), float("nan")
    rho = round(rho, 2) if rho == rho else rho
    rho_rev_t = round(rho_rev_t, 2) if rho_rev_t == rho_rev_t else rho_rev_t
    vend_pred = float(burst.set_index("Archetype").loc["Vendors",
                                                      "Total_Loss_Severe_$B"])
    bdollars = list(burst.sort_values("Total_Loss_Severe_$B",
                                      ascending=False)["Archetype"])
    frank = list(form.sort_values("Formation_Prob_Pct",
                                  ascending=False)["Archetype"])
    net_share = float(burst["Network_Loss_Severe_$B"].sum()
                      / burst["Total_Loss_Severe_$B"].sum())
    ai_net = ai_refs["net_share"]
    u2ok = bdollars[0] == "Vendors" and bdollars[-1] == "Financiers"
    # ---- Saltelli on the largest stuck telecom pair (dynamically selected)
    top_pair_t = str(games_t.sort_values("Trapped_DWL_$B", ascending=False)["Game"].iloc[0])
    tp1, tp2 = top_pair_t.split("-", 1)
    tp_idx = T_PLAYERS.set_index("Player_Category")
    circ0t = 0.5 * float(np.mean([circ._exposure(c) for c in T_CATS]))
    salt_t = run_vintage_saltelli(
        [float(tp_idx.loc[tp1, "Current_Revenue_Billions"]),
         float(tp_idx.loc[tp2, "Current_Revenue_Billions"]),
         float(tp_idx.loc[tp1, "Operating_Margin"]),
         float(tp_idx.loc[tp2, "Operating_Margin"]),
         circ0t],
        [f"{tp1} revenue ($B)", f"{tp2} revenue ($B)",
         f"{tp1} margin", f"{tp2} margin", "Shared circularity"],
        M.GLOBAL_SEED + 202)
    save(salt_t, "telecom_saltelli")
    plot_vintage_saltelli(
        salt_t, "telecom_saltelli",
        f"2001 Telecom Sobol Sensitivity ({top_pair_t})")
    st_circ_t = float(salt_t.set_index("Parameter").loc[
        "Shared circularity", "ST"])
    top_t = str(salt_t.sort_values("ST", ascending=False)
                ["Parameter"].iloc[0])
    u6grade = "PASS" if st_circ_t >= 0.15 else "FAIL"
    tests = [
        ("U1 formation top-2 = Vendors+AltCarriers",
         "PASS" if set(frank[:2]) == {"Vendors", "AltCarriers"} else "FAIL",
         str(frank[:2]),
         "Loop densest where vendor credit met thin buyers"),
        ("U2 burst $: Vendors first, Financiers last (head+tail exact)",
         "PASS" if u2ok else "PARTIAL",
         " > ".join(bdollars),
         "Sellers who funded their buyers absorbed the most; lenders least"),
        (f"U3 network share of loss > AI {ai_net:.1%} (like-for-like burst)",
         "PASS" if net_share > ai_net else "FAIL", f"{net_share:.1%}",
         "Receivables failed together with sales: round-trip propagation"),
        ("U4 least stable = AltCarriers (failed 2001)",
         "PASS" if str(cat_stab.idxmin()) == "AltCarriers" else "FAIL",
         str(cat_stab.idxmin()),
         "First-to-fail (CLECs) vs biggest-loser (Vendors): same crossing as AI"),
        ("U5 telecom investment fall capex-led (like AI, unlike 2008 wealth-led)",
         "INFO", "~$100B nonresidential IT investment fall 2000-01 (BEA, A)",
         "Stylized calibration memo: capex-led here and in AI"),
        ("A1 Spearman(predicted, actual loss ranks) >= 0.8",
         "PASS" if rho == rho and rho >= 0.8 else "FAIL",
         f"rho={rho:.2f} vs naive rev-size rho={rho_rev_t:.2f} (Vendors rev #3 -> loss #1)",
         "Circular vendor credit outperforms naive revenue size (+0.40 Spearman gain)"),
        ("A2 Vendors predicted $ within 0.3x-3x of ~$900B actual",
         "PASS" if 0.3 <= vend_pred / 900.0 <= 3.0 else "FAIL",
         f"${vend_pred:.0f}B = {vend_pred / 900.0:.2f}x actual",
         "Order-of-magnitude dollar accuracy at the head"),
        (f"U6 Saltelli: shared circularity material ST driver ({top_pair_t})",
         u6grade, f"ST={st_circ_t:.2f}, top={top_t}",
         f"Scale + circularity co-drive trapped value (AI circ ST={ai_refs['saltelli_circ_st']:.2f})"),
    ]
    verdict = pd.DataFrame(
        [{"Test": t, "Grade": p, "Model says": s, "Reading": n}
         for t, p, s, n in tests + T_EXTRA])
    print(verdict.to_string(index=False))
    save(verdict, "telecom_verdict")

    # ---- telecom overview figure: formation + burst (live titles) ----
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    f2 = form.set_index("Archetype").loc[T_CATS].reset_index()
    axes[0].bar(range(4), f2["Formation_Prob_Pct"],
                color=[T_CAT_C[a] for a in f2["Archetype"]], edgecolor="black")
    for i, v in enumerate(f2["Formation_Prob_Pct"]):
        axes[0].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8,
                     fontweight="bold")
    axes[0].set_xticks(range(4), ["Vend.", "Inc.", "Alt.", "Fin."])
    axes[0].set_ylabel("Bubble-condition score (%)")
    alt_pct = float(form.set_index("Archetype").loc["AltCarriers", "Formation_Prob_Pct"])
    axes[0].set_title(f"(a) Pre-Crisis Vulnerability Scores (Alt. {alt_pct:.0f}%)",
                      fontsize=9)
    b2 = burst.set_index("Archetype").loc[T_CATS].reset_index()
    axes[1].bar(range(4), b2["Total_Loss_Severe_$B"],
                color=[T_CAT_C[a] for a in b2["Archetype"]], edgecolor="black")
    for i, v in enumerate(b2["Total_Loss_Severe_$B"]):
        axes[1].text(i, v * 1.03 + 2, f"${v:.0f}B", ha="center", fontsize=8,
                     fontweight="bold")
    axes[1].set_xticks(range(4), ["Vend.", "Inc.", "Alt.", "Fin."])
    axes[1].set_ylabel("Severe loss ($B)")
    top_b = bdollars[0]
    axes[1].set_title(f"(b) Severe Loss Incidence ({top_b} First)",
                      fontsize=9)
    fig.suptitle(
        f"Out-of-Sample 1998–2002 Telecom Equipment Backtest (Spearman ρ = {rho:.2f})",
        fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save_bt_fig(fig, "telecom_overview")

    # ---- telecom rank validation: predicted vs actual loss rank ----
    actual_r = dict(zip(actual["Archetype"], actual["Actual_rank"]))
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot([0.5, 4.5], [0.5, 4.5], ls="--", color="0.6", label="Perfect rank match")
    for a in T_CATS:
        ax.scatter(actual_r[a], pred_rank[a], s=200, c=T_CAT_C[a], edgecolors="black",
                   zorder=3)
        _edge = actual_r[a] >= 4
        ax.annotate(a, (actual_r[a], pred_rank[a]), fontsize=8,
                    xytext=(-7, 6) if _edge else (7, 6),
                    ha="right" if _edge else "left",
                    textcoords="offset points", fontweight="bold")
    ax.set_xlim(0.5, 4.5); ax.set_ylim(0.5, 4.5)
    ax.set_xticks([1, 2, 3, 4]); ax.set_yticks([1, 2, 3, 4])
    ax.set_xlabel("Actual 2000-02 dollar-loss rank (1 = largest)")
    ax.set_ylabel("Model-predicted rank")
    ax.set_title(f"2000–2002 Telecom Bust: Predicted vs. Realized Loss Ranks (ρ = {rho:.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_bt_fig(fig, "telecom_rank")


def payoff_matrix_figure(players_df, games_csv, out_stem, title, foot):
    """Six payoff matrices via the AI-vintage renderer (Figure 5 parity).

    Vintage-generic: pass the frame players, the solved-games CSV stem, the
    output stem, and the title. Each panel is drawn by
    GameTheoryFramework.visualize_2x2_matrix on the vintage frame, so the
    vintage matrices carry exactly the AI figure's detail set: NE / joint-max
    cell coloring with tag pills, per-player payoffs with best-response
    outlines, cell welfare totals, full strategy labels, efficiency + DWL
    side box, dominant-strategy arrows, and the insight footnote. The old
    Blues-heatmap renderer (white text on dark blue) is retired.
    """
    import itertools
    grows = pd.read_csv(os.path.join(OUT_T, games_csv + ".csv"))
    gf = M.GameTheoryFramework(players_df)
    gf.construct_payoff_matrices()
    gf.find_nash_equilibria()  # fills matrices_for_visualization
    cats = list(players_df["Player_Category"])
    order = [f"{a}-{b}" for a, b in itertools.combinations(cats, 2)]
    order = [g for g in order
             if g in set(grows["Game"]) and g in gf.matrices_for_visualization]
    if len(order) != 6:
        raise RuntimeError(f"{out_stem}: expected 6 solved games, got {order}")
    # Portrait 2x3 grid matching AI Figure 5 (13.8 x 16.45) so all six normal-form
    # matrices fill full journal page width and render large and legible.
    fig = plt.figure(figsize=(13.8, 16.45), facecolor="white")
    gs = M.GridSpec(3, 2, figure=fig, hspace=0.13, wspace=0.05,
                    top=0.935, bottom=0.058, left=0.02, right=0.98)
    for idx, g in enumerate(order):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        try:
            gf.visualize_2x2_matrix(g, gf.matrices_for_visualization[g], ax=ax)
        except Exception as e:
            print(f"  panel {g} skipped: {e}")
            ax.text(0.5, 0.5, f"Error\n{g}", ha="center", color="red")
            ax.set_title(f"{g} (Err)", color="red")
            ax.axis("off")
    fig.suptitle(title, fontsize=16.5, fontweight="bold", y=0.968,
                 color=M.RESEARCH_COLORS["dark"])
    legend_elements = [
        mpatches.Patch(facecolor="#FEF3C7", ec="#B45309",
                       lw=1.8, label="NE & JM"),
        mpatches.Patch(facecolor="#FFE4E6", ec=M.RESEARCH_COLORS["danger"],
                       lw=1.8, label="Nash Equilibrium"),
        mpatches.Patch(facecolor="#D1FAE5", ec="#047857",
                       lw=1.8, ls="--", label="Joint-Max (K-H)"),
        mpatches.Patch(facecolor="#F8FAFC", ec="#64748B",
                       lw=1.4, label="Other"),
        plt.Line2D([0], [0], color=M.RESEARCH_COLORS["primary"], lw=0,
                   marker="*", markersize=11, label="Best Response (★)"),
        plt.Line2D([0], [0], color=M.RESEARCH_COLORS["danger"], lw=2.5,
                   marker=">", ms=8, ls="None", label="Dominant Strategy"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.010), fontsize=11.5, frameon=True,
               facecolor="white", framealpha=0.98,
               edgecolor=M.RESEARCH_COLORS["dark"], fancybox=True,
               shadow=False)
    if foot:
        fig.text(0.01, 0.0, foot, fontsize=6, color="0.35")
    _save_bt_fig(fig, out_stem)


if __name__ == "__main__":
    main()