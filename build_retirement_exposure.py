"""Retirement-holder exposure addendum: who holds the wealth-channel loss.

Reads the paper's own severe wealth-channel loss live from
tables/table_7.12_gdp_impact.csv and decomposes it with sourced,
non-pipeline inputs (ICI retirement levels, Fed DFA ownership shares,
Fed heterogeneous-MPC estimates). Nothing here changes the Table 7.12
headline: the heterogeneous-MPC recompute is a labeled memo sensitivity,
and the exposure stock is a sourced floor, not a model estimate.

Outputs: tables/backtest/retirement_exposure.csv/.tex/.xlsx and
figures/retirement_exposure.png (embedded in the appendix).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_T = os.path.join(ROOT, "tables", "backtest")
OUT_F = os.path.join(ROOT, "figures")
GDP_CSV = os.path.join(ROOT, "tables", "table_7.12_gdp_impact.csv")

# ---- sourced inputs (levels, not estimates; December 2026 vintage) --------
# Mag-7 share of S&P 500: ~32.6-32.7% in December 2026 (~$22.1T combined cap,
# down slightly from ~34% summer peak after autumn tech multiple compression).
MAG7_SHARE = 0.327
# ICI latest published US retirement release (Q2-2026 ICI report, current as of
# Dec 2026): equity funds held in 401(k)s $3.7T (of $10.8T 401(k) total); in IRAs $4.8T.
K401_EQUITY_FUNDS_T = 3.7
IRA_EQUITY_FUNDS_T = 4.8
# ICI context levels: 401(k) assets ~$10.1T (Q4-2025); all retirement
# $51.2T (Q2-2026); IRAs $19.9T; govt DB pensions $10.4T; target-date
# funds $4.86T (end-2025).
# Fed DFA (income-ranked): top 10% hold ~87% of equities.
DFA_TOP10 = 0.87
# Top-quintile share is not published as a point number; 0.90-0.93 is the
# band consistent with the sourced top-10% 87%. Stated, not estimated.
TOPQ_BAND = (0.90, 0.93)
# Fed FEDS Notes Aug-2025 (wealth heterogeneity): MPC 0.8c top quintile,
# 7.5c bottom 80%, aggregate ~3.4c.
MPC_TOPQ, MPC_REST = 0.008, 0.075
WEALTH_MPC_UNIFORM = 0.04  # paper's Table 7.12 assumption


def main():
    os.makedirs(OUT_T, exist_ok=True)
    os.makedirs(OUT_F, exist_ok=True)
    gdp = pd.read_csv(GDP_CSV)
    sev = gdp[gdp["Severity"] == "severe"].set_index("Channel")
    wealth_uniform = float(sev.loc["Equity wealth effect", "GDP_Loss_$B"])
    capex = float(sev.loc["AI capex cut", "GDP_Loss_$B"])
    combined = float(sev.loc["Combined", "GDP_Loss_$B"])
    mktcap_loss = wealth_uniform / WEALTH_MPC_UNIFORM

    fund_equity = K401_EQUITY_FUNDS_T + IRA_EQUITY_FUNDS_T
    mag7_floor = fund_equity * MAG7_SHARE

    hetero, ret_slice, ret_cons = [], [], []
    for q in TOPQ_BAND:
        eff = q * MPC_TOPQ + (1 - q) * MPC_REST
        hetero.append(mktcap_loss * eff)
        ret_slice.append(mktcap_loss * (1 - q))
        ret_cons.append(mktcap_loss * (1 - q) * MPC_REST)

    rows = [
        ("401(k) equity-fund assets ($T, ICI Q2-2026)", K401_EQUITY_FUNDS_T,
         "S: ICI retirement assets Q2-2026 ($3.7T equity funds in 401(k)s)"),
        ("IRA equity-fund assets ($T, ICI Q2-2026)", IRA_EQUITY_FUNDS_T,
         "S: ICI Q2-2026 ($4.8T equity funds in IRAs)"),
        ("Mag-7 share of S&P 500 (Dec-2026)", MAG7_SHARE,
         "S: S&P 500 Dec-2026 index concentration (~32.6-32.7% weight, ~$22.1T combined cap); 0.327 used"),
        ("Retirement fund-held Big Tech equity floor ($T)",
         round(mag7_floor, 2),
         f"{fund_equity:.1f}T fund equity x {MAG7_SHARE:.2f} market-weight; excludes hybrids, DB "
         "direct holdings, taxable accounts (caveat: equity funds include non-S&P/intl holdings)"),
        ("Top-10% share of equities (Fed DFA)", DFA_TOP10,
         "S: Fed Distributional Financial Accounts via 22V/FH analysis"),
        ("Paper BEA/Fed-Z.1 US household wealth drag, severe ($B)", wealth_uniform,
         f"Live: tables/table_7.12_gdp_impact.csv (58% US household equity share x MPC {WEALTH_MPC_UNIFORM:.2f})"),
        ("Implied US household-held impaired equity base ($B)", round(mktcap_loss, 1),
         f"{wealth_uniform:.1f} / {WEALTH_MPC_UNIFORM:.2f}: US resident household impaired equity base (Fed Z.1 58% share)"),
        ("Heterogeneous-MPC wealth channel memo ($B)",
         f"{min(hetero):.1f}-{max(hetero):.1f}",
         f"Memo: same ${mktcap_loss:.1f}B US household base x (q x {MPC_TOPQ:.3f} + (1-q) x {MPC_REST:.3f}), "
         "q in [0.90, 0.93] anchored on DFA top-10% 87% (total-wealth quintile MPCs; "
         "illiquid 401k/IRA flow is an upper bound)"),
        ("High-MPC holders' balance-sheet slice ($B)",
         f"{min(ret_slice):.1f}-{max(ret_slice):.1f}",
         "Memo: (1-q) of the market-cap loss sits with 7.5c households"),
        ("That slice's consumption drag ($B)",
         f"{min(ret_cons):.1f}-{max(ret_cons):.1f}",
         "Memo: slice x 0.075; adequacy shock beyond this flow"),
        ("Uniform capex channel, severe ($B)", capex,
         "Live: Table 7.12 (unchanged by this addendum)"),
        ("Combined GDP, uniform ($B)", combined,
         "Live: Table 7.12 headline, unchanged"),
    ]
    df = pd.DataFrame(rows, columns=["Metric", "Value", "Provenance"])
    df.to_csv(os.path.join(OUT_T, "retirement_exposure.csv"), index=False)
    import contextlib as _cl, io as _io
    with _cl.redirect_stdout(_io.StringIO()), _cl.redirect_stderr(_io.StringIO()):
        from ai_ecosystem_model import TableGenerator as _TG
    with open(os.path.join(OUT_T, "retirement_exposure.tex"), "w", encoding="utf-8") as f:
        f.write(_TG._table_latex(df, "Retirement exposure memo", "retirement_exposure"))
    try:
        df.to_excel(os.path.join(OUT_T, "retirement_exposure.xlsx"),
                    index=False)
    except Exception as e:
        print("  xlsx skipped:", e)
    print("  wrote tables/backtest/retirement_exposure")

    # NOTE: dollar signs are escaped (\$) throughout: a bare $ opens
    # mathtext and eats inter-word spaces (the "2.9TExposurefloor" bug).
    with _cl.redirect_stdout(_io.StringIO()), _cl.redirect_stderr(_io.StringIO()):
        from ai_ecosystem_model import apply_glossy_figure_style as _apply_gloss
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    axes[0].bar(["401(k) equity\nfunds", "IRA equity\nfunds"],
                [K401_EQUITY_FUNDS_T, IRA_EQUITY_FUNDS_T],
                width=0.52, color=["#0057B8", "#D9480F"], edgecolor="#0F172A")
    axes[0].axhline(mag7_floor, color="#047857", ls="--", lw=2.0, zorder=3.5)
    axes[0].text(0.5, mag7_floor + 0.14,
                 rf"Big Tech slice ~\${mag7_floor:.1f}T ({MAG7_SHARE*100:.1f}% index weight)",
                 fontsize=8.5, color="#047857", fontweight="bold",
                 ha="center", va="bottom", zorder=4.5,
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF",
                           edgecolor="#047857", lw=1.2, alpha=0.96))
    axes[0].set_ylim(0, max(IRA_EQUITY_FUNDS_T * 1.18, 5.5))
    axes[0].set_ylabel(r"Fund-held equity (\$T)", fontsize=10)
    axes[0].set_title("(a) Retirement Equity Base (ICI)", fontsize=10.5, pad=8)

    b_r = axes[1].bar(["Uniform 0.04 MPC\n(baseline)", "Quintile-Weighted MPC\n(sensitivity)"],
                      [wealth_uniform, float(np.mean(hetero))],
                      width=0.52, yerr=[0, float(np.ptp(hetero)) / 2],
                      capsize=5, color=["#0057B8", "#AD1457"], edgecolor="#0F172A",
                      error_kw={"ecolor": "#0F172A", "lw": 1.4})
    for bar, val, eh in zip(b_r, [wealth_uniform, float(np.mean(hetero))], [0.0, float(np.ptp(hetero)) / 2]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + eh + 0.35,
                     rf"\${val:.1f}B", ha="center", va="bottom",
                     fontsize=9, fontweight="bold", color="#0F172A")
    axes[1].set_ylim(0, wealth_uniform * 1.24)
    axes[1].set_ylabel(r"Consumption drag (\$B)", fontsize=10)
    axes[1].set_title(rf"(b) Wealth Drag on \${mktcap_loss:.1f}B Equity Loss", fontsize=10.5, pad=8)
    fig.suptitle(rf"Retirement Equity Exposure (\${mag7_floor:.1f}T Floor) and Heterogeneous-MPC Sensitivity",
                 fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.4)
    _apply_gloss(fig)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_F, "retirement_exposure." + ext),
                    bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)
    print("  wrote figures/retirement_exposure.png/.pdf")
    print(f"  memo: hetero wealth ${min(hetero):.1f}-{max(hetero):.1f}B "
          f"vs uniform ${wealth_uniform:.1f}B; "
          f"Mag-7 floor ${mag7_floor:.2f}T")


if __name__ == "__main__":
    main()
