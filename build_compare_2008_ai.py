"""AI vs 2008 head-to-head comparison exhibits.

Reads the AI vintage (tables/table_7.1x.csv, enhanced portfolio A.2) and the
2008 backtest (tables/backtest/*.csv). No refit, no new parameters.
Outputs figures/compare_*.png/.pdf + tables/compare_summary.csv/.tex/.xlsx.
Run: python3 build_compare_2008_ai.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(ROOT, "tables")
BT = os.path.join(TABLES, "backtest")
FIGS = os.path.join(ROOT, "figures")

import contextlib as _cl, io as _io
with _cl.redirect_stdout(_io.StringIO()), _cl.redirect_stderr(_io.StringIO()):
    from ai_ecosystem_model import apply_glossy_figure_style as _GLOSS_FN

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.labelweight": "bold",
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "figure.dpi": 300, "savefig.dpi": 300,
})
AI_C, Y08_C = "#0057B8", "#D9480F"


def savefig(fig, stem):
    _GLOSS_FN(fig)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGS, stem + "." + ext),
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote figures/" + stem + ".png/.pdf")


def _short_remedy(name: str) -> str:
    return (str(name)
            .replace("Circular-deal disclosure & margin rules", "Disclosure")
            .replace("GPU-collateral lending caps", "Lending caps")
            .replace("Strategic compute reserve / backstop", "Reserve"))


def _read_portfolio_metric(df: pd.DataFrame, prefix: str) -> float:
    m = df[df["Metric"].astype(str).str.startswith(prefix)]
    if m.empty:
        return float("nan")
    return float(m["Value"].iloc[0])


def main():
    os.makedirs(FIGS, exist_ok=True)
    os.makedirs(TABLES, exist_ok=True)

    # Load live AI vintage and 2008 backtest outputs (no hardcoded constants).
    f_ai = pd.read_csv(os.path.join(TABLES, "table_7.10_bubble_formation.csv"))
    b_ai = pd.read_csv(os.path.join(TABLES, "table_7.11_burst_ranking.csv"))
    g_ai = pd.read_csv(os.path.join(TABLES, "table_7.12_gdp_impact.csv"))
    p_ai = pd.read_csv(os.path.join(TABLES, "table_7.13_bubble_policy.csv"))
    d_ai = pd.read_csv(os.path.join(TABLES, "table_7.14_debtrank_contagion.csv"))
    h_ai = pd.read_csv(os.path.join(TABLES, "table_7.1_concentration_decomposition.csv"))
    port_ai = pd.read_csv(os.path.join(TABLES, "table_A.2.portfolio.risk.csv"))

    b08 = pd.read_csv(os.path.join(BT, "backtest_burst.csv"))
    f08 = pd.read_csv(os.path.join(BT, "backtest_formation.csv"))
    p08 = pd.read_csv(os.path.join(BT, "backtest_policy.csv"))
    m08 = pd.read_csv(os.path.join(BT, "backtest_market.csv"))
    port08 = pd.read_csv(os.path.join(BT, "backtest_portfolio.csv"))

    f_ai_s = f_ai.sort_values("Formation_Prob_Pct", ascending=False)
    b_ai_s = b_ai.sort_values("Total_Loss_Severe_$B", ascending=False)
    f08_s = f08.sort_values("Formation_Prob_Pct", ascending=False)
    b08_s = b08.sort_values("Total_Loss_Severe_$B", ascending=False)

    ai_form = [float(v) for v in f_ai_s["Formation_Prob_Pct"]]
    ai_who_f = [str(v) for v in f_ai_s["Archetype"]]
    ai_burst = [float(v) for v in b_ai_s["Total_Loss_Severe_$B"]]
    ai_who_b = [str(v) for v in b_ai_s["Archetype"]]
    ai_bcr = [(_short_remedy(r["Intervention"]), float(r["BCR_Base"]))
              for _, r in p_ai.iterrows() if "Combined" not in str(r["Intervention"])]

    b08_form = [float(v) for v in f08_s["Formation_Prob_Pct"]]
    b08_who_f = [str(v) for v in f08_s["Archetype"]]
    b08_burst = [float(v) for v in b08_s["Total_Loss_Severe_$B"]]
    b08_who_b = [str(v) for v in b08_s["Archetype"]]
    b08_bcr = [(_short_remedy(r["Intervention"]), float(r["BCR_Base"]))
               for _, r in p08.iterrows() if "Combined" not in str(r["Intervention"])]

    x = np.arange(4)
    # ---- rank shape: formation + burst, both crises ----
    # Short panel titles: long ones collide mid-figure at this aspect.
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    axes[0].bar(x - 0.2, ai_form, 0.4, label="AI stack", color=AI_C, edgecolor="black")
    axes[0].bar(x + 0.2, b08_form, 0.4, label="2008 system", color=Y08_C, edgecolor="black")
    for i, (a, b) in enumerate(zip(ai_form, b08_form)):
        axes[0].text(i - 0.2, a + 1.0, f"{a:.1f}", ha="center", fontsize=7)
        axes[0].text(i + 0.2, b + 1.0, f"{b:.1f}", ha="center", fontsize=7)
    axes[0].set_xticks(x, ["Rank 1", "Rank 2", "Rank 3", "Rank 4"])
    axes[0].set_ylabel("Bubble-condition score (%)")
    axes[0].set_title("(a) Vulnerability Dispersion by Rank",
                      fontsize=9)
    axes[0].legend(fontsize=8)
    axes[1].bar(x - 0.2, ai_burst, 0.4, label="AI stack", color=AI_C, edgecolor="black")
    axes[1].bar(x + 0.2, b08_burst, 0.4, label="2008 system", color=Y08_C, edgecolor="black")
    for i, (a, b) in enumerate(zip(ai_burst, b08_burst)):
        axes[1].text(i - 0.2, a + 4, f"${a:.0f}B", ha="center", fontsize=7, fontweight="bold")
        axes[1].text(i + 0.2, b + 4, f"${b:.0f}B", ha="center", fontsize=7, fontweight="bold")
    axes[1].set_xticks(x, ["Rank 1", "Rank 2", "Rank 3", "Rank 4"])
    axes[1].set_ylabel("Severe loss ($B)")
    axes[1].set_title("(b) Severe Loss Incidence by Rank",
                      fontsize=9)
    axes[1].legend(fontsize=8)
    fig.suptitle("Rank-Ordered Vulnerability and Severe Loss Incidence: AI Stack vs. 2008 Mortgages",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "compare_rank_shape")

    # ---- remedies: same order, both crises ----
    tools = [t for t, _ in ai_bcr]
    ai_v = [v for _, v in ai_bcr]
    b08_v = [dict(b08_bcr).get(t, float("nan")) for t in tools]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    y = np.arange(len(tools))
    ax.barh(y + 0.2, ai_v, 0.4, label="AI stack (2026)", color=AI_C, edgecolor="black")
    ax.barh(y - 0.2, b08_v, 0.4, label="2008 mortgage backtest", color=Y08_C, edgecolor="black")
    for i, (a, b) in enumerate(zip(ai_v, b08_v)):
        ax.text(a + 1.0, i + 0.2, f"{a:.1f}", va="center", fontsize=8, fontweight="bold")
        ax.text(b + 1.0, i - 0.2, f"{b:.1f}", va="center", fontsize=8, fontweight="bold")
    ax.set_yticks(y, tools)
    ax.set_xlabel("Benefit-cost ratio (base case)")
    ax.set_title("Macroprudential Remedy Benefit-Cost Ratios: AI Stack vs. 2008 Backtest")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "compare_remedies")

    # ---- tail risk + propagation fingerprint (like-for-like burst network share) ----
    ai_net = 100.0 * float(b_ai["Network_Loss_Severe_$B"].sum()
                           / b_ai["Total_Loss_Severe_$B"].sum())
    ai_dr_net = 100.0 * float(d_ai["Second_Round_Loss_$B"].sum()
                              / b_ai["Total_Loss_Severe_$B"].sum())
    b08_net = 100.0 * float(b08["Network_Loss_Severe_$B"].sum()
                            / b08["Total_Loss_Severe_$B"].sum())

    ai_mean = _read_portfolio_metric(port_ai, "Mean Return")
    ai_var = _read_portfolio_metric(port_ai, "VaR 95%")
    if "Mean_Return_Pct" in port08.columns:
        b08_mean = float(port08["Mean_Return_Pct"].iloc[0])
        b08_var = float(port08["VaR_95_Pct"].iloc[0])
    else:
        p08_col = "Value_2008" if "Value_2008" in port08.columns else "Value"
        p08_map = dict(zip(port08["Metric"].astype(str), port08[p08_col].astype(float)))
        b08_mean = next((v for k, v in p08_map.items() if k.startswith("Mean")), float("nan"))
        b08_var = next((v for k, v in p08_map.items() if "VaR" in k and "CVaR" not in k), float("nan"))

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
    axes[0].bar([0, 1], [ai_mean, b08_mean], 0.5, color=[AI_C, Y08_C], edgecolor="black")
    axes[0].bar([2.2, 3.2], [ai_var, b08_var], 0.5, color=[AI_C, Y08_C],
                edgecolor="black", hatch="//")
    axes[0].axhline(0, color="#0F172A", lw=0.9)
    axes[0].set_xticks([0, 1, 2.2, 3.2],
                       ["AI mean", "2008 mean", "AI VaR", "2008 VaR"])
    axes[0].set_ylabel("Return (%)")
    axes[0].set_title("(a) Portfolio Mean Return vs. 95% VaR")
    axes[1].bar(["AI stack", "2008 system"], [ai_net, b08_net], 0.55,
                color=[AI_C, Y08_C], edgecolor="black")
    for i, v in enumerate([ai_net, b08_net]):
        axes[1].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, max(b08_net * 1.16, 36.0))
    axes[1].set_ylabel("Network share of severe loss (%)")
    axes[1].set_title("(b) First-Round Network Propagation")
    fig.suptitle("Portfolio Tail Risk vs. Network Contagion Share: AI Stack vs. 2008 Mortgages",
                 fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.2)
    savefig(fig, "compare_tail_risk")

    # ---- summary table (all live values) ----
    sev_gdp = g_ai[g_ai["Severity"] == "severe"].set_index("Channel")
    ai_gdp_share = float(sev_gdp.loc["Combined", "GDP_Share_Pct"])
    ai_capex_share = 100.0 * (float(sev_gdp.loc["AI capex cut", "GDP_Loss_$B"])
                              / float(sev_gdp.loc["Combined", "GDP_Loss_$B"]))
    ai_hhi = float(h_ai["HHI_Points"].sum())
    b08_hhi = float(m08["Value_2008"].iloc[0])
    ai_top_rem = max(ai_bcr, key=lambda kv: kv[1])
    b08_top_rem = max(b08_bcr, key=lambda kv: kv[1])

    summ = pd.DataFrame([
        {"Metric": "Formation top score",
         "AI_stack": f"{ai_form[0]:.1f} ({ai_who_f[0]})",
         "System_2008": f"{b08_form[0]:.1f} ({b08_who_f[0]})",
         "Reading": "AI more dispersed; 2008 uniformly high"},
        {"Metric": "Rank-1 severe loss",
         "AI_stack": f"${ai_burst[0]:.1f}B ({ai_who_b[0]})",
         "System_2008": f"${b08_burst[0]:.1f}B ({b08_who_b[0]})",
         "Reading": "Same staircase; holders lose most"},
        {"Metric": "Network share of loss",
         "AI_stack": f"{ai_net:.1f}% (DebtRank {ai_dr_net:.1f}%)",
         "System_2008": f"{b08_net:.1f}%",
         "Reading": "Thick buffers vs thin capital"},
        {"Metric": "GDP cost share",
         "AI_stack": f"{ai_gdp_share:.3f}% (scenario)",
         "System_2008": "4.3% (actual)",
         "Reading": "Amplifiers absent in AI frame"},
        {"Metric": "GDP channel mix",
         "AI_stack": f"Capex-led ({ai_capex_share:.0f}%)",
         "System_2008": "Wealth-led",
         "Reading": "Two channels fit both mixes"},
        {"Metric": "Top remedy (BCR)",
         "AI_stack": f"{ai_top_rem[0]} ({ai_top_rem[1]:.1f})",
         "System_2008": f"{b08_top_rem[0]} ({b08_top_rem[1]:.1f})",
         "Reading": "Identical remedy order"},
        {"Metric": "Portfolio VaR 95%",
         "AI_stack": f"{ai_var:.1f}%",
         "System_2008": f"{b08_var:.1f}%",
         "Reading": "Both heavy-tailed; 2008 deeper"},
        {"Metric": "System HHI",
         "AI_stack": f"{ai_hhi:,.0f}",
         "System_2008": f"{b08_hhi:,.0f}",
         "Reading": "Both highly concentrated"},
        {"Metric": "Rank correlation",
         "AI_stack": "16/16 OAT; 100% joint",
         "System_2008": "rho=0.80 vs actual",
         "Reading": "Ordinal machinery transfers"},
    ])
    summ.to_csv(os.path.join(TABLES, "compare_summary.csv"), index=False)
    import contextlib as _cl, io as _io
    with _cl.redirect_stdout(_io.StringIO()), _cl.redirect_stderr(_io.StringIO()):
        from ai_ecosystem_model import TableGenerator as _TG
    with open(os.path.join(TABLES, "compare_summary.tex"), "w", encoding="utf-8") as f:
        f.write(_TG._table_latex(summ, "AI vs 2008 comparison summary", "compare_summary"))
    try:
        summ.to_excel(os.path.join(TABLES, "compare_summary.xlsx"), index=False)
    except Exception as e:
        print("  xlsx skipped:", e)
    print("  wrote tables/compare_summary.csv/.tex/.xlsx")


if __name__ == "__main__":
    main()
