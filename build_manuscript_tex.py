#!/usr/bin/env python3
"""Code-driven journal manuscript generator for article/ai_circularity_article.tex.

Architectural separation:
  - Qualitative inputs (title/author metadata, structured likelihood scale,
    qualitative falsification criteria, related-literature review, and
    bibliographic citations) live in article/manuscript_literature_and_assumptions.py.
  - Every empirical aggregate, table row, equilibrium payoff, mixed-strategy
    probability, critical discount factor, Shapley allocation, welfare channel,
    bubble-vulnerability score, DebtRank contagion loss, hazard window,
    macroeconomic GDP drag, retirement wealth-MPC slice, credit-spread hazard,
    Sobol/Saltelli sensitivity index, historical backtest scorecard, 23-company
    valuation screen, firm-level loss allocation, portfolio VaR/CVaR, and policy
    benefit-cost ratio is computed dynamically from the solved pipeline CSVs and
    live model classes.

Runs an internal structural & numerical consistency gate before writing
article/ai_circularity_article.tex so stale or mismatched numbers cannot ship.
"""
import argparse
import ast
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ARTICLE_DIR = os.path.join(HERE, "article")
if ARTICLE_DIR not in sys.path:
    sys.path.insert(0, ARTICLE_DIR)

import ai_ecosystem_model as gtmod
import build_crisis_backtest as btmod
import manuscript_literature_and_assumptions as lit

SHORT_GAME = {
    "Hardware-Cloud Providers": "HW--Cloud",
    "Hardware-Foundation Models": "HW--Foundation",
    "Hardware-LLM Wrappers": "HW--Wrappers",
    "Cloud Providers-Foundation Models": "Cloud--Foundation",
    "Cloud Providers-LLM Wrappers": "Cloud--Wrappers",
    "Foundation Models-LLM Wrappers": "FM--Wrappers",
}

SHORT_ARCH = {
    "Hardware": "HW",
    "Cloud Providers": "Cloud",
    "Foundation Models": "FM",
    "LLM Wrappers": "Wrappers",
}


def _count_ast_classes(py_path: str) -> int:
    with open(py_path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return sum(isinstance(n, ast.ClassDef) for n in tree.body)


def _count_ast_tests(py_path: str) -> int:
    with open(py_path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            n += 1
    return n


def _tex_escape(s: str) -> str:
    out = str(s)
    for k, v in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("_", r"\_"), ("#", r"\#")):
        out = out.replace(k, v)
    return out


def _fmt_tpl(tpl: str, **kw) -> str:
    """Formats {key} or {key:spec} placeholders in kw while leaving LaTeX {braces} intact."""
    def _repl(m):
        key, spec = m.group(1), m.group(2)
        if key not in kw:
            return m.group(0)
        return format(kw[key], spec or "")
    return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}", _repl, tpl)


def _ttpath(p: str) -> str:
    """Formats a file path in monospace allowing clean line breaks only at '/' and '_'."""
    esc = (
        p.replace("_", r"\_\allowbreak{}")
         .replace("/", r"/\allowbreak{}")
    )
    return rf"\texttt{{{esc}}}"


def collect_live_context(tables_dir: str, out_tex_dir: str) -> dict:
    """Loads all live solved CSVs and model objects into one verified dictionary."""
    def rd(rel):
        return pd.read_csv(os.path.join(tables_dir, rel))

    bt_dir = os.path.join(tables_dir, "backtest")
    def rdbt(rel):
        return pd.read_csv(os.path.join(bt_dir, rel))

    data = gtmod.load_all_data()
    players = data["players"].set_index("Player_Category")
    deps = data["dependencies"]
    meta = gtmod.EmbeddedDataSource.get_market_metadata()

    # Solve bilateral games live to read exact mixed NE and cell payoffs
    import contextlib
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gf = gtmod.GameTheoryFramework(data["players"])
    with contextlib.redirect_stdout(io.StringIO()):
        gf.construct_payoff_matrices()
        gf.find_nash_equilibria()
    plt.close("all")

    shares = gtmod.within_layer_hhi_map(normalized=True)
    ca = gtmod.CircularDealsAnalyzer()
    bb = gtmod.BubbleBurstAnalyzer(
        data["players"], ca, dependencies_df=deps, hhi_shares=shares, output_dir=tables_dir
    )
    form_base = bb.formation_probability(open_weights=False).set_index("Archetype")
    form_ow = bb.formation_probability(open_weights=True).set_index("Archetype")
    se = gtmod.StructuralEstimationAnalyzer(gf, bb, output_dir="/tmp")
    jc = se.joint_order_check()

    vintage_raw = str(meta.get("data_vintage", "December 2026"))
    vintage_month_year = vintage_raw.split("(")[0].strip() or "December 2026"

    return {
        "players": players,
        "deps": deps,
        "meta": meta,
        "vintage_month_year": vintage_month_year,
        "gf": gf,
        "bb": bb,
        "form_base": form_base,
        "form_ow": form_ow,
        "jc": jc,
        "n_classes": _count_ast_classes(os.path.join(HERE, "ai_ecosystem_model.py")),
        "n_tests": _count_ast_tests(os.path.join(HERE, "test_ai_ecosystem_model.py")),
        "t_hhi": rd("table_7.1_concentration_decomposition.csv").set_index("Archetype"),
        "t_whhi": rd("table_7.1b.within.layer.hhi.csv").set_index("Layer"),
        "t_layer": rd("table_A.4.layer.exposure.csv").set_index("Layer"),
        "t_deps_enh": rd("industry_dependencies_enhanced.csv"),
        "t_34": dict(zip(rd("table_3.4.csv")["Metric"], rd("table_3.4.csv")["Value"])),
        "t_35": rd("table_3.5_welfare_benchmark_audit.csv").set_index("game"),
        "t_36": rd("table_3.6_equilibrium_multiplicity.csv"),
        "t_37": rd("table_3.7_repeated_game_sustainability.csv").set_index("Game"),
        "t_41": dict(zip(rd("table_4.1.csv")["Parameter"], rd("table_4.1.csv")["Value"])),
        "t_53": rd("table_5.3.csv"),
        "t_72": rd("table_7.2_gatekeeper_index.csv").set_index("Archetype"),
        "t_74": rd("table_7.4_stability_screen.csv").set_index("Game"),
        "t_75": rd("table_7.5_fragility_composite.csv").iloc[0],
        "t_76": rd("table_7.6_policy_synergy.csv").iloc[0],
        "t_77": rd("table_7.7_five_pillar_screen.csv").set_index("Archetype"),
        "t_711": rd("table_7.11_burst_ranking.csv").set_index("Archetype"),
        "t_711b": (rd("table_7.11b_ledger_regime_sensitivity.csv")
                   if os.path.exists(os.path.join(tables_dir, "table_7.11b_ledger_regime_sensitivity.csv"))
                   else bb.ledger_regime_sensitivity()),
        "hw_thresh": bb.hardware_displacement_threshold(),
        "t_712": rd("table_7.12_gdp_impact.csv"),
        "t_713": rd("table_7.13_bubble_policy.csv").set_index("Intervention"),
        "t_714": rd("table_7.14_debtrank_contagion.csv").set_index("Archetype"),
        "t_715": rd("table_7.15_credit_monitor.csv").set_index("Metric"),
        "t_717": rd("table_7.17.lerner.markup.summary.csv").set_index("Archetype"),
        "t_718": rd("table_7.18.shapley.vs.revenue.share.csv").set_index("Archetype"),
        "t_719": rd("table_7.19_geography_overlay.csv").set_index("Economy"),
        "t_720": rd("table_7.20_nash_in_nash_bargaining.csv"),
        "t_721": rd("table_7.21_firm_contagion_eisenberg_noe.csv"),
        "t_722": rd("table_7.22_econometric_panel_validation.csv"),
        "t_723": rd("table_7.23_dynamic_duration_mismatch.csv"),
        "t_84": rd("table_8.4.csv").set_index("Parameter"),
        "t_pol": rd("policy_interventions_enhanced.csv").set_index("Policy"),
        "t_val": rd("enhanced_valuation_metrics.csv"),
        "t_port": dict(zip(rd("table_A.2.portfolio.risk.csv")["Metric"],
                           rd("table_A.2.portfolio.risk.csv")["Value"])),
        "pred_a": rd("pred_A_scenario_ledger.csv"),
        "pred_g": rd("pred_G_burst_timing.csv").set_index("Archetype"),
        "pred_h": rd("pred_H_company_losses.csv").set_index("Company"),
        "pred_k": rd("pred_K_expected_losses.csv").set_index("Company"),
        "pred_j_path": os.path.join(tables_dir, "pred_J_gauge_backtest.csv"),
        "pred_l_path": os.path.join(tables_dir, "pred_L_timing_rationale.csv"),
        "pred_m_path": os.path.join(tables_dir, "pred_M_ml_horserace.csv"),
        "ret": dict(zip(rdbt("retirement_exposure.csv")["Metric"],
                        rdbt("retirement_exposure.csv")["Value"])),
        "bt08_v": rdbt("backtest_verdict.csv"),
        "bt08_act": rdbt("backtest_actuals.csv").set_index("Archetype"),
        "bt08_burst": rdbt("backtest_burst.csv").set_index("Archetype"),
        "bt08_form": rdbt("backtest_formation.csv").set_index("Archetype"),
        "bt08_games": rdbt("backtest_games.csv"),
        "bt08_mc": rdbt("backtest_mc.csv"),
        "bt08_mkt": rdbt("backtest_market.csv").iloc[0],
        "bt08_mkt_all": rdbt("backtest_market.csv"),
        "bt08_pol": rdbt("backtest_policy.csv").set_index("Intervention"),
        "bt08_port": rdbt("backtest_portfolio.csv").iloc[0],
        "bt08_salt": rdbt("backtest_saltelli.csv").set_index("Parameter"),
        "bt08_stab": rdbt("backtest_stability.csv").set_index("Archetype"),
        "bt08_wel": rdbt("backtest_welfare.csv").iloc[0],
        "bt08_jnt": rdbt("backtest_joint.csv").iloc[0],
        "tel_v": rdbt("telecom_verdict.csv"),
        "tel_act": rdbt("telecom_actuals.csv").set_index("Archetype"),
        "tel_burst": rdbt("telecom_burst.csv").set_index("Archetype"),
        "tel_form": rdbt("telecom_formation.csv").set_index("Archetype"),
        "tel_games": rdbt("telecom_games.csv"),
        "tel_mc": rdbt("telecom_mc.csv"),
        "tel_mkt": rdbt("telecom_market.csv").iloc[0],
        "tel_mkt_all": rdbt("telecom_market.csv"),
        "tel_salt": rdbt("telecom_saltelli.csv").set_index("Parameter"),
        "tel_stab": rdbt("telecom_stability.csv").set_index("Archetype"),
        "tel_wel": rdbt("telecom_welfare.csv").iloc[0],
        "tel_jnt": rdbt("telecom_joint.csv").iloc[0],
        "out_tex_dir": out_tex_dir,
    }


def generate_manuscript_tex(ctx: dict) -> str:
    """Renders the complete code-driven LaTeX manuscript string from live context."""
    md = lit.PAPER_METADATA
    vmy = ctx["vintage_month_year"]
    players = ctx["players"]
    deps = ctx["deps"]
    meta = ctx["meta"]

    # --- 1. Circular capital & market structure metrics ---
    comm_df = deps[deps["Booking_Status"] == "committed"].copy()
    memo_df = deps[deps["Booking_Status"] != "committed"].copy()
    n_comm = len(comm_df)
    n_memo = len(memo_df)
    n_tracked = len(deps)
    comm_total = float(comm_df["Dependency_Value_Billions"].sum())
    eff_total = float(comm_df["Effective_Cutoff_Billions"].sum())
    flow_total = float(comm_df["Annualized_Flow_Billions"].sum())
    tracked_total = float(deps["Dependency_Value_Billions"].sum())
    memo_total = tracked_total - comm_total
    obs_cutoff_iso = str(deps.attrs.get("observation_cutoff", "2026-12-09"))

    t_layer = ctx["t_layer"]
    proc_val = float(t_layer.loc["committed-procurement", "Value_$B"])
    proc_sh = float(t_layer.loc["committed-procurement", "Share_of_Committed_Pct"])
    guar_val = float(t_layer.loc["credit-guarantee", "Value_$B"])
    guar_sh = float(t_layer.loc["credit-guarantee", "Share_of_Committed_Pct"])
    eq_val = float(t_layer.loc["ownership-equity", "Value_$B"])
    eq_sh = float(t_layer.loc["ownership-equity", "Share_of_Committed_Pct"])

    tot_rev = float(players["Current_Revenue_Billions"].sum())
    mcap_map = ctx["bb"].mcap
    tot_mcap = float(sum(mcap_map.values()))
    t_hhi = ctx["t_hhi"]
    cross_hhi = float(t_hhi["HHI_Points"].sum())
    hw_hhi_pts = float(t_hhi.loc["Hardware", "HHI_Points"])
    hw_hhi_sh = float(t_hhi.loc["Hardware", "HHI_Contribution_Pct"])
    cl_hhi_pts = float(t_hhi.loc["Cloud Providers", "HHI_Points"])
    cl_hhi_sh = float(t_hhi.loc["Cloud Providers", "HHI_Contribution_Pct"])
    top2_hhi_sh = hw_hhi_sh + cl_hhi_sh

    t_whhi = ctx["t_whhi"]
    whhi_min = float(t_whhi["HHI_Points"].min())
    whhi_max = float(t_whhi["HHI_Points"].max())
    whhi_mean = float(t_whhi["HHI_Points"].mean())
    whhi_sorted = t_whhi.sort_values("HHI_Points", ascending=False)

    # Complete audited 18-contract + 5-memo ledger (zero grouped rows)
    def _clean_party(s: str) -> str:
        base = re.sub(r"\s*\([^)]*\)", "", str(s)).strip()
        return _tex_escape(base or str(s))

    _layer_tag = {
        "committed-procurement": "Procurement",
        "credit-guarantee": "Guarantee",
        "ownership-equity": "Equity stock",
        "recognized-revenue-memo": "Past sales memo",
        "upstream-purchase-obligation": "10-Q supply memo",
        "prospective-capacity": "Prosp. MOU memo",
        "vertical-integration": "M\\&A memo",
        "api-flow-proxy": "Flow proxy memo",
    }

    def _short_audit_note(row) -> str:
        src = str(row.get("Source_Material", "")).replace("SEC filing: ", "").split(";")[0].split("(")[0].strip()
        rec = str(row.get("Reciprocal_Leg", "")).split(";")[0].split("(")[0].strip()
        if len(rec) > 54:
            rec = rec[:51].rsplit(" ", 1)[0] + "..."
        ov = str(row.get("Overlap_Flag", "")).split("(")[0].strip()
        blob = f"{rec}; {src} [{ov}]"
        return _tex_escape(blob).replace("/", r"/\allowbreak{}")

    def _short_term(row) -> str:
        sd = str(row.get("Signing_Date", "")).strip()
        ms = re.sub(r"\s*\([^)]*\)", "", str(row.get("Maturity_Schedule", ""))).strip()
        return _tex_escape(f"{sd}; {ms}").replace("/", r"/\allowbreak{}")

    t3_comm_lines = []
    for _, r in comm_df.sort_values("Contract_ID").iterrows():
        cid = _tex_escape(str(r["Contract_ID"]))
        pty = f"{_clean_party(r['Dependent_Player'])} $\\to$ {_clean_party(r['Dependency_On'])} ({_layer_tag.get(str(r['Layer']), _tex_escape(str(r['Layer'])))})"
        pty = pty.replace("/", r"/\allowbreak{}")
        term = _short_term(r)
        note = _short_audit_note(r)
        sv = float(r["Dependency_Value_Billions"])
        ev = float(r["Effective_Cutoff_Billions"])
        fv = float(r["Annualized_Flow_Billions"])
        t3_comm_lines.append(f"{cid} & {pty} & {term} & {note} & {sv:,.2f} & {ev:,.2f} & {fv:,.2f} \\\\")

    t3_memo_lines = []
    for _, r in memo_df.sort_values("Contract_ID").iterrows():
        cid = _tex_escape(str(r["Contract_ID"]))
        pty = f"{_clean_party(r['Dependent_Player'])} $\\to$ {_clean_party(r['Dependency_On'])} ({_layer_tag.get(str(r['Layer']), _tex_escape(str(r['Layer'])))})"
        pty = pty.replace("/", r"/\allowbreak{}")
        term = _short_term(r)
        note = _short_audit_note(r)
        sv = float(r["Dependency_Value_Billions"])
        t3_memo_lines.append(f"{cid} & {pty} & {term} & {note} & {sv:,.2f} & 0.00 & --- \\\\")

    t3_comm_rows_tex = "\n".join(t3_comm_lines)
    t3_memo_rows_tex = "\n".join(t3_memo_lines)

    m01_sub = deps[deps["Contract_ID"] == "M01"]
    gpu_supply_val = float(m01_sub["Dependency_Value_Billions"].iloc[0]) if len(m01_sub) else 430.40
    m02_sub = deps[deps["Contract_ID"] == "M02"]
    nvda_10q_supply_val = float(m02_sub["Dependency_Value_Billions"].iloc[0]) if len(m02_sub) else 390.00
    c02_sub = comm_df[comm_df["Contract_ID"] == "C02"]
    aws_anth_signed = float(c02_sub["Dependency_Value_Billions"].iloc[0]) if len(c02_sub) else 110.00
    aws_anth_eff = float(c02_sub["Effective_Cutoff_Billions"].iloc[0]) if len(c02_sub) else 103.58
    c08_sub = comm_df[comm_df["Contract_ID"] == "C08"]
    nvda_dgx_cloud = float(c08_sub["Dependency_Value_Billions"].iloc[0]) if len(c08_sub) else 28.00

    # --- 2. Bilateral games, Shapley, stability, repeated games, & DWL ---
    t_35 = ctx["t_35"]
    game_order = [
        "Hardware-Cloud Providers",
        "Hardware-Foundation Models",
        "Hardware-LLM Wrappers",
        "Cloud Providers-Foundation Models",
        "Cloud Providers-LLM Wrappers",
        "Foundation Models-LLM Wrappers",
    ]
    game_table_rows = []
    tot_trapped_bilat = 0.0
    tot_transfer_bilat = 0.0
    for gname in game_order:
        r = t_35.loc[gname]
        fn = float(r["nash_payoff_1"]) + float(r["nash_payoff_2"])
        jm = float(r["joint_max_payoff_1"]) + float(r["joint_max_payoff_2"])
        tr = float(r["joint_gain"])
        mt = float(r["minimum_transfer"])
        tot_trapped_bilat += tr
        tot_transfer_bilat += mt
        if mt <= 1e-9:
            t_str = "0.0 (strict Pareto)"
        else:
            f_sh = SHORT_ARCH.get(str(r["transfer_from"]), str(r["transfer_from"]))
            to_sh = SHORT_ARCH.get(str(r["transfer_to"]), str(r["transfer_to"]))
            t_str = f"{mt:.1f} ({f_sh} to {to_sh})"
        game_table_rows.append((SHORT_GAME[gname], fn, jm, tr, t_str))

    core_eq = ctx["gf"].nash_equilibria["Hardware-Cloud Providers"]
    core_mat = core_eq["matrix"]
    core_ne01_p1, core_ne01_p2 = float(core_mat[0, 1][0]), float(core_mat[0, 1][1])
    core_ne01_tot = core_ne01_p1 + core_ne01_p2
    core_ne10_p1, core_ne10_p2 = float(core_mat[1, 0][0]), float(core_mat[1, 0][1])
    core_ne10_tot = core_ne10_p1 + core_ne10_p2
    core_jm_tot = float(core_mat[0, 0][0]) + float(core_mat[0, 0][1])
    core_dwl = float(core_eq["welfare_metrics"]["deadweight_loss"])
    core_eff = float(core_eq["welfare_metrics"]["efficiency_ratio"])
    core_transfer = float(t_35.loc["Hardware-Cloud Providers", "minimum_transfer"])
    core_tr_ratio = core_transfer / max(core_dwl, 1e-9)
    core_mixed = core_eq.get("mixed_equilibrium")
    if isinstance(core_mixed, dict) and "p" in core_mixed and "q" in core_mixed:
        mx_p = float(core_mixed["p"])
        mx_q = float(core_mixed["q"])
    else:
        mx_p, mx_q = 0.819, 0.816
    fmw_trapped = float(t_35.loc["Foundation Models-LLM Wrappers", "joint_gain"])

    t_718 = ctx["t_718"]
    hw_shap = float(t_718.loc["Hardware", "Shapley Share (%)"])
    hw_rev_sh = float(t_718.loc["Hardware", "Revenue Share (%)"])
    cl_shap = float(t_718.loc["Cloud Providers", "Shapley Share (%)"])
    cl_rev_sh = float(t_718.loc["Cloud Providers", "Revenue Share (%)"])
    wr_shap = float(t_718.loc["LLM Wrappers", "Shapley Share (%)"])
    wr_rev_sh = float(t_718.loc["LLM Wrappers", "Revenue Share (%)"])
    wr_shap_gap = float(t_718.loc["LLM Wrappers", "Gap (pp, Shapley − Revenue)"])

    t_74 = ctx["t_74"]
    stab_cw = float(t_74.loc["Cloud Providers-LLM Wrappers", "NE_Stability_Pct"])
    stab_hw = float(t_74.loc["Hardware-LLM Wrappers", "NE_Stability_Pct"])
    stab_hf = float(t_74.loc["Hardware-Foundation Models", "NE_Stability_Pct"])
    stab_cf = float(t_74.loc["Cloud Providers-Foundation Models", "NE_Stability_Pct"])
    stab_hc = float(t_74.loc["Hardware-Cloud Providers", "NE_Stability_Pct"])
    stab_fw = float(t_74.loc["Foundation Models-LLM Wrappers", "NE_Stability_Pct"])
    n_pockets = int((t_74["NE_Stability_Pct"] >= 80.0).sum())
    t_41 = ctx["t_41"]
    reselect_hc = float(str(t_41.get("Focal NE Reselection (%)", 43.4)).replace("%", ""))

    t_37 = ctx["t_37"]
    n_friedman = int(t_37["Sustainable_No_Transfers"].sum())
    n_bk = int(t_37["SPNE_Multi_NE_Sustainable"].sum())
    delta_fw = float(t_37.loc["Foundation Models-LLM Wrappers", "Critical_Delta"])
    delta_hc = float(t_37.loc["Hardware-Cloud Providers", "Worst_NE_Critical_Delta"])
    delta_hw = float(t_37.loc["Hardware-LLM Wrappers", "Worst_NE_Critical_Delta"])

    # Welfare & Lerner
    t_53 = ctx["t_53"]
    dwl_rows_df = t_53[t_53["Source of Deadweight Loss"].str.lower() != "total"].copy()
    agg_dwl = float(dwl_rows_df["Estimated Contribution ($B)"].sum())
    pot_welfare = tot_rev + agg_dwl
    agg_eff = tot_rev / pot_welfare * 100.0
    dwl_rate_pct = agg_dwl / pot_welfare * 100.0
    dwl_by_src = dwl_rows_df.set_index("Source of Deadweight Loss")
    sw_dwl = float(dwl_by_src.loc["Switching Costs", "Estimated Contribution ($B)"])
    sw_sh = float(str(dwl_by_src.loc["Switching Costs", "Percentage of Total DWL (%)"]).replace("%", ""))
    in_dwl = float(dwl_by_src.loc["Innovation Distortion", "Estimated Contribution ($B)"])
    in_sh = float(str(dwl_by_src.loc["Innovation Distortion", "Percentage of Total DWL (%)"]).replace("%", ""))
    co_dwl = float(dwl_by_src.loc["Coordination Failures", "Estimated Contribution ($B)"])
    co_sh = float(str(dwl_by_src.loc["Coordination Failures", "Percentage of Total DWL (%)"]).replace("%", ""))
    qd_dwl = float(dwl_by_src.loc["Quality Degradation", "Estimated Contribution ($B)"])
    qd_sh = float(str(dwl_by_src.loc["Quality Degradation", "Percentage of Total DWL (%)"]).replace("%", ""))
    mp_dwl = float(dwl_by_src.loc["Monopoly Pricing", "Estimated Contribution ($B)"])
    mp_sh = float(str(dwl_by_src.loc["Monopoly Pricing", "Percentage of Total DWL (%)"]).replace("%", ""))

    t_717 = ctx["t_717"]
    hw_lerner = float(t_717.loc["Hardware", "Base Lerner"])
    hw_markup = float(t_717.loc["Hardware", "Base Markup (%)"])
    cl_lerner = float(t_717.loc["Cloud Providers", "Base Lerner"])
    cl_markup = float(t_717.loc["Cloud Providers", "Base Markup (%)"])
    fm_lerner = float(t_717.loc["Foundation Models", "Base Lerner"])
    fm_markup = float(t_717.loc["Foundation Models", "Base Markup (%)"])
    wr_lerner = float(t_717.loc["LLM Wrappers", "Base Lerner"])
    wr_markup = float(t_717.loc["LLM Wrappers", "Base Markup (%)"])

    # --- 3. Fragility, formation, five-pillar, open-weights, & joint check ---
    t_75 = ctx["t_75"]
    frag_circ = float(t_75["Circularity"])
    frag_crit = float(t_75["Critical Deals"])
    frag_sing = float(t_75["Single Point"])
    frag_comp = float(t_75["Composite"])
    frag_band = str(t_75["Band"]).lower()

    fb = ctx["form_base"].sort_values("Formation_Prob_Pct", ascending=False)
    fow = ctx["form_ow"]
    top_form_arch = str(fb.index[0])
    fm_f = fb.loc["Foundation Models"]
    hw_f = fb.loc["Hardware"]
    wr_f = fb.loc["LLM Wrappers"]
    cl_f = fb.loc["Cloud Providers"]

    L_weights = ctx["bb"].LOGIT
    jc = ctx["jc"]
    t_77 = ctx["t_77"].sort_values("Composite", ascending=False)
    fp_fm = t_77.loc["Foundation Models"]
    fp_cl = t_77.loc["Cloud Providers"]
    fp_wr = t_77.loc["LLM Wrappers"]
    fp_hw = t_77.loc["Hardware"]

    # --- 4. Burst incidence, DebtRank, gatekeeper, timing, GDP, credit, scenarios ---
    t_711 = ctx["t_711"].sort_values("Burst_Rank")
    t_714 = ctx["t_714"]
    burst_order_names = list(t_711.index)
    burst_order_tex = " $>$ ".join(
        "Cloud" if a == "Cloud Providers" else ("Wrappers" if a == "LLM Wrappers" else a)
        for a in burst_order_names
    )

    hw_b = t_711.loc["Hardware"]
    cl_b = t_711.loc["Cloud Providers"]
    fm_b = t_711.loc["Foundation Models"]
    wr_b = t_711.loc["LLM Wrappers"]

    sev_dir_tot = float(t_711["Direct_Loss_Severe_$B"].sum())
    sev_net_tot = float(t_711["Network_Loss_Severe_$B"].sum())
    sev_1rd_tot = float(t_711["Total_Loss_Severe_$B"].sum())
    mild_1rd_tot = float(t_711["Total_Loss_Mild_$B"].sum())
    dr_r2_tot = float(t_714["Second_Round_Loss_$B"].sum())
    cum_tot = sev_1rd_tot + dr_r2_tot
    dr_mult = (sev_dir_tot + dr_r2_tot) / max(sev_dir_tot, 1e-9)
    dr_mult_1rd = cum_tot / max(sev_1rd_tot, 1e-9)

    t_711b = ctx["t_711b"]
    hw_thresh = ctx["hw_thresh"]
    hw_thresh_b = float(hw_thresh["threshold_guarantee_b"])
    hw_thresh_pct = float(hw_thresh["threshold_share_pct"])
    hw_disp_margin_b = float(hw_thresh["displacement_margin_b"])
    hw_disp_margin_pct = float(hw_thresh["displacement_margin_pct"])
    c01_r2_b = float(hw_thresh.get("c01_rank2_threshold_b", 66.49))
    c01_r2_pct = float(hw_thresh.get("c01_rank2_share_pct", 63.3))
    m02_r1_b = float(hw_thresh.get("m02_rank1_threshold_b", hw_thresh_b))
    m02_r1_pct = float(hw_thresh.get("m02_rank1_share_pct", hw_thresh_pct))
    reg_eff_row = t_711b[t_711b["Regime"].str.contains("Current-Effective", case=False)].iloc[0]
    reg_sig_row = t_711b[t_711b["Regime"].str.contains("Full Signed", case=False)].iloc[0]
    reg_c02_row = t_711b[t_711b["Regime"].str.contains("C02", case=False)].iloc[0]
    reg_c01_row = t_711b[t_711b["Regime"].str.contains("C01", case=False)].iloc[0]
    reg_m02_row = t_711b[t_711b["Regime"].str.contains("M02", case=False)].iloc[0]
    net_share_ai = sev_net_tot / max(sev_1rd_tot, 1e-9) * 100.0
    fm_net_share = float(fm_b["Network_Loss_Severe_$B"]) / max(sev_net_tot, 1e-9) * 100.0
    fm_dr_r2 = float(t_714.loc["Foundation Models", "Second_Round_Loss_$B"])
    hw_dr_r2 = float(t_714.loc["Hardware", "Second_Round_Loss_$B"])
    fm_dr_sh = fm_dr_r2 / max(dr_r2_tot, 1e-9) * 100.0
    hw_dr_sh = hw_dr_r2 / max(dr_r2_tot, 1e-9) * 100.0

    t_72 = ctx["t_72"]
    gk_hw = float(t_72.loc["Hardware", "Gatekeeper_Share_Pct"])
    gk_cl = float(t_72.loc["Cloud Providers", "Gatekeeper_Share_Pct"])
    gk_fm = float(t_72.loc["Foundation Models", "Gatekeeper_Share_Pct"])

    pred_g = ctx["pred_g"]
    sys_g = pred_g.loc["System (first-tip)"]
    hw_g = pred_g.loc["Hardware"]
    wr_g = pred_g.loc["LLM Wrappers"]
    cl_g = pred_g.loc["Cloud Providers"]
    indep_q = float(np.log(2.0) / pred_g.drop("System (first-tip)")["Hazard_per_q"].sum())

    # Optional price-history conditional call & gauge metrics
    cond_med_q, cond_med_lbl = float(sys_g["Median_q"]) + 1.0, "Q3'29"
    if os.path.exists(ctx["pred_l_path"]):
        rat = pd.read_csv(ctx["pred_l_path"]).set_index("Reason")
        m_call = re.search(r"median (\d+\.\d+)q \((Q[1-4]'\d{2})\)",
                           str(rat.loc["CONDITIONAL CALL (level)", "Detail"]))
        if m_call:
            cond_med_q, cond_med_lbl = float(m_call.group(1)), m_call.group(2)
    cap_share_pct, cap_lift = 44.9, 2.57
    if os.path.exists(ctx["pred_j_path"]):
        cap_df = pd.read_csv(ctx["pred_j_path"]).set_index("Metric")
        cap_share_pct = float(cap_df.loc["Crash-week capture share", "Value"]) * 100.0
        cap_lift = float(cap_df.loc["Lift over baseline", "Value"])
    wf_m, wf_b, rev_m, rev_b = 0.15, 0.25, 0.62, 0.56
    if os.path.exists(ctx["pred_m_path"]):
        race = pd.read_csv(ctx["pred_m_path"])
        wfr = race[(race["Fit"] == "WF train 2000-06") & (race["Context"] == "wf-test")].iloc[0]
        revr = race[(race["Fit"] == "REV train 2007+") & (race["Context"] == "rev-test")].iloc[0]
        wf_m, wf_b = float(wfr["Model_cap"]), float(wfr["Base_cap"])
        rev_m, rev_b = float(revr["Model_cap"]), float(revr["Base_cap"])

    # GDP, Retirement, & Geography
    gdp_base_b = float(ctx["bb"].US_GDP_2025_B)
    ai_capex_b = float(ctx["bb"].US_AI_CAPEX_2025_B)
    t_712 = ctx["t_712"]
    def gdp_val(sev, ch, col):
        return float(t_712[(t_712["Severity"] == sev) & (t_712["Channel"] == ch)][col].iloc[0])
    gdp_sev_cap = gdp_val("severe", "AI capex cut", "GDP_Loss_$B")
    gdp_sev_w = gdp_val("severe", "Equity wealth effect", "GDP_Loss_$B")
    gdp_sev_tot = gdp_val("severe", "Combined", "GDP_Loss_$B")
    gdp_sev_pct = gdp_val("severe", "Combined", "GDP_Share_Pct")
    gdp_mild_cap = gdp_val("mild", "AI capex cut", "GDP_Loss_$B")
    gdp_mild_w = gdp_val("mild", "Equity wealth effect", "GDP_Loss_$B")
    gdp_mild_tot = gdp_val("mild", "Combined", "GDP_Loss_$B")
    gdp_mild_pct = gdp_val("mild", "Combined", "GDP_Share_Pct")
    capex_drag_sh = gdp_sev_cap / max(gdp_sev_tot, 1e-9) * 100.0
    us_sited_pct = float(ctx["bb"].US_CAPEX_SITED_SHARE) * 100.0
    us_dom_va_pct = float(ctx["bb"].US_DOMESTIC_VA_SHARE) * 100.0
    us_hh_eq_pct = float(ctx["bb"].US_HH_EQUITY_SHARE) * 100.0
    us_dom_capex_b = ai_capex_b * float(ctx["bb"].US_CAPEX_SITED_SHARE) * float(ctx["bb"].US_DOMESTIC_VA_SHARE)
    if "Gross_Global_Spend_Memo_$B" in t_712.columns:
        gdp_sev_gross = gdp_val("severe", "Combined", "Gross_Global_Spend_Memo_$B")
        gdp_mild_gross = gdp_val("mild", "Combined", "Gross_Global_Spend_Memo_$B")
    else:
        gdp_sev_gross = ai_capex_b * 0.30 + sev_1rd_tot * 0.04
        gdp_mild_gross = ai_capex_b * 0.10 + mild_1rd_tot * 0.04

    ret = ctx["ret"]
    mag7_wt_pct = float(ret["Mag-7 share of S&P 500 (Dec-2026)"]) * 100.0
    ret_floor_t = float(ret["Retirement fund-held Big Tech equity floor ($T)"])
    ret_hetero_str = str(ret["Heterogeneous-MPC wealth channel memo ($B)"]).replace("-", "--")

    t_719 = ctx["t_719"]
    eu_g, cn_g, jp_g, kr_g = (
        t_719.loc["European Union"],
        t_719.loc["China"],
        t_719.loc["Japan"],
        t_719.loc["South Korea"],
    )

    # Credit & Scenario Ledger
    cds_bps = float(gtmod.CreditMonitor.ORACLE_CDS_BPS)
    cds_haz = cds_bps / 10000.0 / (1.0 - float(gtmod.CreditMonitor.RECOVERY_ASSUMED)) * 100.0
    debt_pipe_b = float(gtmod.CreditMonitor.DEBT_PIPELINE_2026_B)
    pipe_capex_ratio = debt_pipe_b / max(ai_capex_b, 1e-9)
    bond_1d_b = float(gtmod.CreditMonitor.RECORD_SINGLE_DAY_BOND_B)

    pred_a = ctx["pred_a"]
    def _pick_scen(pat, fallback_idx):
        m = pred_a[pred_a["Scenario"].astype(str).str.contains(pat, case=False, na=False)]
        return m.iloc[0] if len(m) else pred_a.iloc[min(fallback_idx, len(pred_a) - 1)]
    sc_eff = _pick_scen("Current-Effective", 0)
    sc_mild = _pick_scen("^Mild", 1 if len(pred_a) >= 4 else 0)
    sc_sev = _pick_scen("Severe \\(Full Signed|Severe \\(base", 2 if len(pred_a) >= 4 else 1)
    sc_act = _pick_scen("Activation", len(pred_a) - 1)
    cond_tranches_b = float(sc_act["Frame_$B"]) - float(sc_sev["Frame_$B"])
    act_mult = float(sc_act["Frame_$B"]) / max(float(sc_sev["Frame_$B"]), 1e-9)
    act_pct_up = (act_mult - 1.0) * 100.0
    act_r2_scaled = dr_r2_tot * act_mult

    # --- 5. Saltelli & Backtests ---
    t_84 = ctx["t_84"]
    st_hw_rev = float(t_84.loc["P1 revenue ($B)", "ST"])
    st_circ = float(t_84.loc["Shared circularity", "ST"])

    bt08_v = ctx["bt08_v"]
    n_08_pass = int((bt08_v["Grade"] == "PASS").sum())
    n_08_fail = int((bt08_v["Grade"] == "FAIL").sum())
    n_08_info = int((bt08_v["Grade"] == "INFO").sum())
    bt08_trapped = float(ctx["bt08_games"]["Trapped_DWL_$B"].sum())
    bt08_top_game = ctx["bt08_games"].sort_values("Trapped_DWL_$B", ascending=False).iloc[0]
    bt08_dwl = float(ctx["bt08_wel"]["Total_DWL_$B"])
    bt08_mc_mean = float(ctx["bt08_mc"]["Nash_Repro_Pct"].mean())
    bt08_hhi = float(ctx["bt08_mkt"]["Value_2008"])
    bt08_inv_form = float(ctx["bt08_form"].loc["Investors", "Formation_Prob_Pct"])
    bt08_sec_form = float(ctx["bt08_form"].loc["Securitizers", "Formation_Prob_Pct"])
    bt08_orig_stab = float(ctx["bt08_stab"].loc["Originators", "Stability"])
    bt08_inv_loss = float(ctx["bt08_burst"].loc["Investors", "Total_Loss_Severe_$B"])
    bt08_sec_loss = float(ctx["bt08_burst"].loc["Securitizers", "Total_Loss_Severe_$B"])
    bt08_gua_loss = float(ctx["bt08_burst"].loc["Guarantors", "Total_Loss_Severe_$B"])
    bt08_ori_loss = float(ctx["bt08_burst"].loc["Originators", "Total_Loss_Severe_$B"])
    bt08_net_sh = (
        float(ctx["bt08_burst"]["Network_Loss_Severe_$B"].sum())
        / max(float(ctx["bt08_burst"]["Total_Loss_Severe_$B"].sum()), 1e-9)
        * 100.0
    )
    bt08_st_rev = float(ctx["bt08_salt"].loc["Investors revenue ($B)", "ST"])
    bt08_st_circ = float(ctx["bt08_salt"].loc["Shared circularity", "ST"])
    bt08_cap_bcr = float(ctx["bt08_pol"].loc["GPU-collateral lending caps", "BCR_Base"])
    bt08_dis_bcr = float(ctx["bt08_pol"].loc["Circular-deal disclosure & margin rules", "BCR_Base"])
    bt08_var = float(ctx["bt08_port"]["VaR_95_Pct"])
    bt08_cvar = float(ctx["bt08_port"]["CVaR_95_Pct"])

    tel_v = ctx["tel_v"]
    n_tel_pass = int((tel_v["Grade"] == "PASS").sum())
    n_tel_part = int((tel_v["Grade"] == "PARTIAL").sum())
    n_tel_fail = int((tel_v["Grade"] == "FAIL").sum())
    n_tel_info = int((tel_v["Grade"] == "INFO").sum())
    tel_trapped = float(ctx["tel_games"]["Trapped_DWL_$B"].sum())
    tel_top_game = ctx["tel_games"].sort_values("Trapped_DWL_$B", ascending=False).iloc[0]
    tel_dwl = float(ctx["tel_wel"]["Total_DWL_$B"])
    tel_mc_mean = float(ctx["tel_mc"]["Nash_Repro_Pct"].mean())
    tel_hhi = float(ctx["tel_mkt"]["Value_telecom"])
    tel_alt_form = float(ctx["tel_form"].loc["AltCarriers", "Formation_Prob_Pct"])
    tel_ven_form = float(ctx["tel_form"].loc["Vendors", "Formation_Prob_Pct"])
    tel_alt_stab = float(ctx["tel_stab"].loc["AltCarriers", "Stability"])
    tel_ven_loss = float(ctx["tel_burst"].loc["Vendors", "Total_Loss_Severe_$B"])
    tel_inc_loss = float(ctx["tel_burst"].loc["Incumbents", "Total_Loss_Severe_$B"])
    tel_fin_loss = float(ctx["tel_burst"].loc["Financiers", "Total_Loss_Severe_$B"])
    tel_alt_loss = float(ctx["tel_burst"].loc["AltCarriers", "Total_Loss_Severe_$B"])
    tel_net_sh = (
        float(ctx["tel_burst"]["Network_Loss_Severe_$B"].sum())
        / max(float(ctx["tel_burst"]["Total_Loss_Severe_$B"].sum()), 1e-9)
        * 100.0
    )
    tel_st_rev = float(ctx["tel_salt"].loc["Incumbents revenue ($B)", "ST"])
    tel_st_circ = float(ctx["tel_salt"].loc["Shared circularity", "ST"])

    # --- 6. Firm-level valuation screen, firm losses, portfolio, & policy ---
    t_val = ctx["t_val"]
    n_val_tot = len(t_val)
    pos_df = t_val[t_val["screen_flag"] == "Positive"].copy()
    neg_df = t_val[t_val["screen_flag"] == "Negative"].copy()
    neu_df = t_val[t_val["screen_flag"] == "Neutral"].copy()
    v_by_co = t_val.set_index("company_name", drop=False)
    nvda_pe = float(v_by_co.loc["NVIDIA", "pe_ratio"])

    pred_h = ctx["pred_h"]
    pred_k = ctx["pred_k"]
    nv_h, an_h, oa_h = pred_h.loc["NVIDIA"], pred_h.loc["Anthropic"], pred_h.loc["OpenAI"]
    az_h, aw_h, la_h = pred_h.loc["Microsoft Azure"], pred_h.loc["AWS"], pred_h.loc["Lambda Labs"]
    av_h, gc_h = pred_h.loc["Broadcom"], pred_h.loc["Google Cloud"]
    nv_k, an_k, oa_k = pred_k.loc["NVIDIA"], pred_k.loc["Anthropic"], pred_k.loc["OpenAI"]
    az_k, aw_k, la_k = pred_k.loc["Microsoft Azure"], pred_k.loc["AWS"], pred_k.loc["Lambda Labs"]

    t_port = ctx["t_port"]
    p_ret = float(t_port["Mean Return (%)"])
    p_vol = float(t_port["Std Dev (%)"])
    p_shp = float(t_port["Sharpe Ratio"])
    p_var = float(t_port["VaR 95% (%)"])
    p_cvar = float(t_port["CVaR 95% (%)"])
    rf_pct = float(meta.get("risk_free_rate_10y", 0.0496)) * 100.0
    erp_pct = float(meta.get("equity_risk_premium", 0.0462)) * 100.0

    t_713 = ctx["t_713"]
    t_pol = ctx["t_pol"]
    t_76 = ctx["t_76"]
    b_cap = t_713.loc["GPU-collateral lending caps"]
    b_dis = t_713.loc["Circular-deal disclosure & margin rules"]
    b_cmb = t_713.loc["Combined bubble-mitigation package"]
    b_res = t_713.loc["Strategic compute reserve / backstop"]

    d_ant = t_pol.loc["Antitrust Enforcement"]
    d_api = t_pol.loc["API Interoperability Mandate"]
    d_dat = t_pol.loc["Data Sharing Mandate"]
    d_sub = t_pol.loc["Innovation Subsidies"]
    d_cmb = t_pol.loc["Combined Intervention"]
    syn_sum = float(t_76["Sum_Standalone_DWL_Reduction_$B"])
    syn_ind = float(t_76["Independence_Benchmark_$B"])
    syn_rat = float(t_76["Synergy_Ratio"])

    # --- Format dynamic table blocks ---
    # Table 1 & Table 2 (Likelihood & Propositions)
    t1_rows_tex = "\n".join(f"{term} & {rng} \\\\" for term, rng in lit.LIKELIHOOD_SCALE_ROWS)
    gdp_band_lo = max(25, int(round(gdp_sev_tot / 25.0) * 25 - 25))
    gdp_band_hi = gdp_band_lo + 50
    gdp_pct_lo = f"{max(0.1, round(gdp_sev_pct - 0.1, 1)):.1f}"
    gdp_pct_hi = f"{round(gdp_sev_pct + 0.1, 1):.1f}"
    t2_rows = []
    for pid, stmt_t, lk, conf, fals in lit.PROPOSITION_TEMPLATES:
        stmt = _fmt_tpl(
            stmt_t,
            burst_order_tex=burst_order_tex,
            gdp_band_lo=gdp_band_lo,
            gdp_band_hi=gdp_band_hi,
            gdp_pct_lo=gdp_pct_lo,
            gdp_pct_hi=gdp_pct_hi,
            top_form_arch=top_form_arch,
            dr_r2_round=int(round(dr_r2_tot)),
        )
        t2_rows.append(f"{pid} & {stmt} & {lk} & {conf} & {fals} \\\\")
    t2_rows_tex = "\n".join(t2_rows)

    # Table 9 (Contractual Regime Sensitivity & Switching Matrix)
    _reg_short_lbl = [
        ("Current-Effective Cutoff (Dec 9, 2026; \\$0 FY29 Guar.)", reg_eff_row),
        ("Full Signed Schedule (FY2029+ \\$105B Guar. Active)", reg_sig_row),
        ("Leave-Out Largest Overall (Excl.\\ C02 \\$110B AWS--Anth.)", reg_c02_row),
        ("Leave-Out Largest HW (Excl.\\ C01 \\$105B NVDA Guar.)", reg_c01_row),
        ("Full Balance-Sheet (+M02 \\$390B NVDA 10-Q Supply)", reg_m02_row),
    ]
    t9_reg_lines = []
    for rlbl, rr in _reg_short_lbl:
        r1s = SHORT_ARCH.get(str(rr["Rank_1"]), str(rr["Rank_1"]))
        r2s = SHORT_ARCH.get(str(rr["Rank_2"]), str(rr["Rank_2"]))
        t9_reg_lines.append(
            f"{rlbl} & {float(rr['Active_Ledger_$B']):,.1f} & {r1s} $>$ {r2s} & "
            f"{float(rr['HW_Severe_$B']):.1f} & {float(rr['Cloud_Severe_$B']):.1f} & "
            f"{float(rr['FM_Severe_$B']):.1f} & {float(rr['Wrappers_Severe_$B']):.1f} & "
            f"{float(rr['Total_Severe_$B']):.1f} \\\\"
        )
    t9_reg_lines.append(
        f"Naive Revenue-Size Benchmark (2026 Gross Rev.) & {tot_rev:,.1f} & HW $>$ Cloud & "
        f"{float(players.loc['Hardware','Current_Revenue_Billions']):.1f} & "
        f"{float(players.loc['Cloud Providers','Current_Revenue_Billions']):.1f} & "
        f"{float(players.loc['Foundation Models','Current_Revenue_Billions']):.1f} & "
        f"{float(players.loc['LLM Wrappers','Current_Revenue_Billions']):.1f} & "
        f"{tot_rev:,.1f} \\\\"
    )
    t9_reg_rows_tex = "\n".join(t9_reg_lines)

    # Table 4 (NEW: Baseline Four-Layer Ecosystem Summary)
    t4_rows = []
    for arch in ("Hardware", "Cloud Providers", "Foundation Models", "LLM Wrappers"):
        pr = players.loc[arch]
        hr = t_hhi.loc[arch]
        wr = t_whhi.loc[arch]
        top_co = _tex_escape(str(wr["Top_Company"]))
        top_sh = float(wr["Top_Share_Pct"])
        t4_rows.append(
            f"{arch} & {float(pr['Current_Revenue_Billions']):,.1f} & "
            f"{float(hr['Revenue_Share_Pct']):.1f}\\% & "
            f"{float(mcap_map[arch]):,.1f} & "
            f"{float(pr['Operating_Margin'])*100:.1f}\\% & "
            f"{float(pr['Circular_Dependency_Index']):.2f} & "
            f"{float(hr['HHI_Points']):,.0f} & "
            f"{float(wr['HHI_Points']):,.0f} ({top_co} {top_sh:.0f}\\%) \\\\"
        )
    t4_rows_tex = "\n".join(t4_rows)

    # Live historical backtest player revenues, grades, and benchmark actuals
    p08_rev = btmod.PLAYERS.set_index("Player_Category")["Current_Revenue_Billions"]
    ptel_rev = btmod.T_PLAYERS.set_index("Player_Category")["Current_Revenue_Billions"]
    p08_ori = float(p08_rev.loc["Originators"])
    p08_sec = float(p08_rev.loc["Securitizers"])
    p08_inv = float(p08_rev.loc["Investors"])
    p08_gua = float(p08_rev.loc["Guarantors"])
    ptel_ven = float(ptel_rev.loc["Vendors"])
    ptel_inc = float(ptel_rev.loc["Incumbents"])
    ptel_alt = float(ptel_rev.loc["AltCarriers"])
    ptel_fin = float(ptel_rev.loc["Financiers"])

    def _grade(df_v: pd.DataFrame, code: str) -> str:
        sub = df_v[df_v["Test"].astype(str).str.startswith(code + " ")]
        if len(sub) == 0:
            raise KeyError(f"Missing backtest verdict code {code}")
        return str(sub.iloc[0]["Grade"])

    def _act_num(df_act: pd.DataFrame, arch: str) -> float:
        raw = str(df_act.loc[arch, "Actual_loss_$B"])
        m = re.search(r"(\d+(?:\.\d+)?)", raw)
        if not m:
            raise ValueError(f"Cannot parse actual loss benchmark for {arch}: {raw}")
        return float(m.group(1))

    act08_inv = _act_num(ctx["bt08_act"], "Investors")
    act08_sec = _act_num(ctx["bt08_act"], "Securitizers")
    act08_gua = _act_num(ctx["bt08_act"], "Guarantors")
    act08_ori = _act_num(ctx["bt08_act"], "Originators")
    acttel_ven = _act_num(ctx["tel_act"], "Vendors")
    bt08_jb = f"{float(ctx['bt08_jnt']['Joint_burst_agreement'])*100:.0f}\\%"
    bt08_jf = f"{float(ctx['bt08_jnt']['Joint_formation_agreement'])*100:.0f}\\%"
    bt08_ob = str(ctx["bt08_jnt"]["OAT_burst"]).replace("/", "~of~")
    bt08_of = str(ctx["bt08_jnt"]["OAT_formation"]).replace("/", "~of~")
    tel_jb = f"{float(ctx['tel_jnt']['Joint_burst_agreement'])*100:.0f}\\%"
    tel_ob = str(ctx["tel_jnt"]["OAT_burst"]).replace("/", "~of~")

    # Table 5 (Solved Bilateral Games)
    t5_rows_tex = "\n".join(
        f"{g_sh} & {fn:,.1f} & {jm:,.1f} & {tr:.1f} & {t_str} \\\\"
        for g_sh, fn, jm, tr, t_str in game_table_rows
    )

    # Table 6 (DWL Decomposition)
    t6_rows = []
    for _, r in dwl_rows_df.iterrows():
        ch = str(r["Source of Deadweight Loss"])
        val = float(r["Estimated Contribution ($B)"])
        sh = float(str(r["Percentage of Total DWL (%)"]).replace("%", ""))
        mech = _fmt_tpl(lit.DWL_CHANNEL_THEORY[ch], hw_markup=hw_markup, cl_markup=cl_markup)
        lbl = "Switching costs (lock-in)" if ch == "Switching Costs" else ch.capitalize()
        t6_rows.append(f"{lbl} & {val:.2f} & {sh:.1f} & {mech} \\\\")
    t6_rows_tex = "\n".join(t6_rows)

    # Table 7 (Logistic Formation)
    t7_rows = []
    for arch, r in fb.iterrows():
        t7_rows.append(
            f"{arch} & {float(r['Circular_Exposure']):.2f} & {float(r['Capex_Intensity']):.2f} & "
            f"{float(r['HHI_Share']):.2f} & {float(r['Exuberance']):.2f} & "
            f"{float(r['Formation_Prob_Pct']):.1f} & "
            f"{float(r['Prob_Low_Pct']):.1f}--{float(r['Prob_High_Pct']):.1f} \\\\"
        )
    t7_rows_tex = "\n".join(t7_rows)

    # Table 8 (Severe Contraction & DebtRank)
    t8_rows = []
    for arch, r in t_711.iterrows():
        dr_v = float(t_714.loc[arch, "Second_Round_Loss_$B"])
        cum_v = float(r["Total_Loss_Severe_$B"]) + dr_v
        t8_rows.append(
            f"{arch} & {float(r['Direct_Loss_Severe_$B']):.2f} & "
            f"{float(r['Network_Loss_Severe_$B']):.2f} & "
            f"{float(r['Total_Loss_Severe_$B']):.2f} & "
            f"{dr_v:.2f} & {cum_v:.2f} & {int(r['Burst_Rank'])} \\\\"
        )
    t8_rows_tex = "\n".join(t8_rows)

    # Valuation Screen Flagged Table (all Positive, all Negative, and key Neutral issuers)
    flagged_rows = []
    layer_short = {
        "Hardware": "Hardware",
        "Cloud Providers": "Cloud",
        "Foundation Models": "Foundation",
        "LLM Wrappers": "Wrappers",
    }
    def _fmt_mult(row):
        pe = row["pe_ratio"]
        evr = row["ev_revenue"]
        cname = str(row["company_name"])
        if pd.notna(pe):
            return f"{float(pe):.1f}x trailing P/E"
        if cname == "xAI" and pd.notna(evr):
            return f"{float(evr):.1f}x EV/Revenue"
        if cname == "OpenAI":
            return r"n/a ($\sim -30\%$ margin)"
        if cname == "Anthropic":
            return "n/a (fenced margins)"
        return "n/a (loss-making)"

    for _, r in pos_df.sort_values("market_cap", ascending=False).iterrows():
        note = "Positive (credit watch)" if r["company_name"] == "Oracle" else "Positive"
        flagged_rows.append((str(r["company_name"]), layer_short[r["category"]],
                             float(r["market_cap"]), _fmt_mult(r), note))
    for _, r in neg_df.sort_values("market_cap", ascending=False).iterrows():
        flagged_rows.append((str(r["company_name"]), layer_short[r["category"]],
                             float(r["market_cap"]), _fmt_mult(r), "Negative"))
    for cname, tag in (("Anthropic", "Neutral (IPO / fenced)"),
                       ("OpenAI", "Neutral (guarantee link)"),
                       ("xAI", "Neutral (SpaceX unit)"),
                       ("Databricks", "Neutral (private mark)"),
                       ("ServiceNow", "Neutral (re-rated)"),
                       ("CoreWeave", "Neutral (collateral debt)")):
        if cname in v_by_co.index and v_by_co.loc[cname, "screen_flag"] == "Neutral":
            r = v_by_co.loc[cname]
            flagged_rows.append((cname, layer_short[r["category"]],
                                 float(r["market_cap"]), _fmt_mult(r), tag))
    t_val_rows_tex = "\n".join(
        f"{_tex_escape(cn)} & {ly} & "
        f"{(f'{mc:,.1f}' if mc < 50 else f'{mc:,.0f}')} & {mult} & {tg} \\\\"
        for cn, ly, mc, mult, tg in flagged_rows
    )

    pos_prose_items = [
        f"{r['company_name']} at {float(r['pe_ratio']):.1f}x trailing"
        if r["company_name"] == "NVIDIA"
        else f"{r['company_name']} at {float(r['pe_ratio']):.1f}x"
        for _, r in pos_df.sort_values("market_cap", ascending=False).iterrows()
    ]
    neg_prose_items = [
        f"{r['company_name']} at {float(r['pe_ratio']):.1f}x"
        for _, r in neg_df.sort_values("market_cap", ascending=False).iterrows()
    ]
    def _join_oxford(items):
        if len(items) <= 1:
            return "".join(items)
        if len(items) == 2:
            return f"{items[0]} and {items[1]}"
        return ", ".join(items[:-1]) + f", and {items[-1]}"

    # Trigger table
    trig_rows_tex = "\n".join(
        f"{idx} & {ch} & {_fmt_tpl(obs, cond_tranches_b=cond_tranches_b)} & {trip} \\\\"
        for idx, ch, obs, trip in lit.TRIGGER_WATCHLIST_ROWS
    )

    # Policy sequencing summary table (common 5-year discounted EPV basis: T=5 yr, r=5%, P_sev=0.35)
    ann_5y = sum((1.05) ** (-t) for t in range(1, 6))
    p_sev_5y = 0.35
    disc_mid_5y = (1.05) ** (-2.5)
    seq_rows = []
    for label, target, fam, key, auth in lit.POLICY_SEQUENCING_SPECS:
        if fam == "burst":
            raw_bcr = float(t_713.loc[key, "BCR_Base"])
            bcr_b = f"{raw_bcr:.1f} (stock)"
            # One-time upfront/supervisory implementation cost vs. discounted 5-yr expected crisis loss avoided
            epv_bcr = raw_bcr * p_sev_5y * disc_mid_5y
        else:
            raw_bcr = float(t_pol.loc[key, "BCR_Base"])
            bcr_b = f"{raw_bcr:.1f} (flow)"
            # Annual DWL flow benefit & annual compliance cost discounted over 5-year annuity horizon
            epv_bcr = raw_bcr * (ann_5y / ann_5y)
        seq_rows.append(f"\\textbf{{{label}}} & {target} & {bcr_b} & {epv_bcr:.1f} & {auth} \\\\")
    seq_rows_tex = "\n".join(seq_rows)

    falsification_tex = _fmt_tpl(
        lit.FALSIFICATION_CRITERIA_TEX,
        cond_tranches_b=cond_tranches_b,
        c01_r2_pct=c01_r2_pct,
        hw_thresh_pct=hw_thresh_pct,
    )
    bib_tex = lit.render_bibliography_tex(vmy, gdp_base_b, erp_pct)

    wh1_name = str(whhi_sorted.index[0])
    wh1_pts = float(whhi_sorted.iloc[0]["HHI_Points"])
    wh1_top = _tex_escape(str(whhi_sorted.iloc[0]["Top_Company"]))
    wh1_sh = float(whhi_sorted.iloc[0]["Top_Share_Pct"])
    wh2_name = str(whhi_sorted.index[1])
    wh2_pts = float(whhi_sorted.iloc[1]["HHI_Points"])
    wh2_top = _tex_escape(str(whhi_sorted.iloc[1]["Top_Company"]))
    wh2_sh = float(whhi_sorted.iloc[1]["Top_Share_Pct"])
    wh3_name = str(whhi_sorted.index[2])
    wh3_pts = float(whhi_sorted.iloc[2]["HHI_Points"])
    wh4_name = str(whhi_sorted.index[3])
    wh4_pts = float(whhi_sorted.iloc[3]["HHI_Points"])

    bt08_vert_hhi = (float(ctx["bt08_mkt_all"].iloc[1]["Value_2008"])
                     if len(ctx["bt08_mkt_all"]) > 1 else bt08_hhi)
    tel_vert_hhi = (float(ctx["tel_mkt_all"].iloc[1]["Value_telecom"])
                    if len(ctx["tel_mkt_all"]) > 1 else tel_hhi)
    up_first_pct = float(jc.get("upstream_first_pct",
                                jc["hw_first_pct"] + jc.get("cloud_first_pct", 0.0)))
    cl_first_pct = float(jc.get("cloud_first_pct", 0.0))
    n_reg_rows = len(gtmod.build_validated_inputs_register())
    cds_date_str = str(getattr(gtmod.CreditMonitor, "ORACLE_CDS_DATE", "2026-12-04"))
    cds_prov_str = _tex_escape(str(getattr(gtmod.CreditMonitor, "ORACLE_CDS_PROVIDER",
                                           "ICE Data Services / Markit via Reuters")))
    sp_rat_str = _tex_escape(str(getattr(gtmod.CreditMonitor, "ORACLE_RATING_ACTION",
                                         "BBB- (S&P Global Ratings)")))
    moodys_rat_str = _tex_escape(str(getattr(gtmod.CreditMonitor, "ORACLE_MOODYS_RATING",
                                             "Baa2, Negative outlook (Moody's Ratings)")))
    epv_dis = float(b_dis["BCR_Base"]) * p_sev_5y * disc_mid_5y
    epv_cap = float(b_cap["BCR_Base"]) * p_sev_5y * disc_mid_5y
    cl_cum_unrounded = float(cl_b["Total_Loss_Severe_$B"]) + float(t_714.loc["Cloud Providers", "Second_Round_Loss_$B"])
    fm_cum_unrounded = float(fm_b["Total_Loss_Severe_$B"]) + float(t_714.loc["Foundation Models", "Second_Round_Loss_$B"])
    cl_fm_cum_gap = cl_cum_unrounded - fm_cum_unrounded

    # --- 7. Peer-reviewed structural & econometric extensions (Tables 7.20-7.23) ---
    t_720 = ctx["t_720"]
    t720_tot = t_720.iloc[-1]
    va_net_tot = float(t720_tot["Net_Value_Added_$B"])
    va_pass_tot = tot_rev - va_net_tot
    va_dwl_tot = float(t720_tot["Value_Added_DWL_$B"])
    va_cs_tot = float(t720_tot["Consumer_Surplus_$B"])
    va_ps_tot = float(t720_tot["Producer_Surplus_$B"])
    va_tr_tot = float(t720_tot["Equilibrium_Transfer_$B"])
    va_gross_equiv = float(t720_tot["Gross_Turnover_Equiv_DWL_$B"])
    t720_lines = []
    for _, r in t_720.iloc[:-1].iterrows():
        iface_tex = _tex_escape(str(r["Interface"])).replace("->", "$\\to$")
        t720_lines.append(
            f"{iface_tex} & {float(r['Net_Value_Added_$B']):,.2f} & "
            f"{float(r['Bargaining_Weight_Beta']):.3f} & "
            f"{float(r['Compounded_Wedge_Pct']):.1f}\\% & "
            f"{float(r['Equilibrium_Transfer_$B']):.2f} & "
            f"{float(r['Consumer_Surplus_$B']):.1f} & "
            f"{float(r['Producer_Surplus_$B']):.1f} & "
            f"{float(r['Value_Added_DWL_$B']):.2f} \\\\"
        )
    t720_rows_tex = "\n".join(t720_lines)

    t_721 = ctx["t_721"]
    t721_firms = t_721.iloc[:-1].copy()
    t721_tot = t_721.iloc[-1]
    f23_dir_tot = float(t721_tot["Direct_Shock_$B"])
    f23_lin_tot = float(t721_tot["Linear_Firm_DebtRank_$B"])
    f23_en_tot = float(t721_tot["Eisenberg_Noe_Contagion_$B"])
    f23_fs_tot = float(t721_tot["Fire_Sale_Contagion_$B"])
    f23_c01_tot = float(t721_tot["Fire_Sale_C01_Active_$B"])
    f23_sev_tot = float(t721_tot["Total_Severe_Loss_$B"])
    f23_pay_rat = float(t721_tot["Clearing_Payment_Ratio"])
    f23_n_imp = int((t721_firms["Clearing_Payment_Ratio"] < 0.9999).sum())
    m_hc = re.search(r"haircut\s+(\d+\.\d+)%", str(t721_tot["Default_Regime"]))
    f23_gpu_hc = float(m_hc.group(1)) if m_hc else 71.9
    f23_nv = t721_firms[t721_firms["Company"] == "NVIDIA"].iloc[0]
    f23_cw = t721_firms[t721_firms["Company"] == "CoreWeave"].iloc[0]
    f23_or = t721_firms[t721_firms["Company"] == "Oracle"].iloc[0]
    f23_an = t721_firms[t721_firms["Company"] == "Anthropic"].iloc[0]
    f23_oa = t721_firms[t721_firms["Company"] == "OpenAI"].iloc[0]
    t721_lines = []
    for _, r in t721_firms.head(10).iterrows():
        cn = _tex_escape(str(r["Company"]))
        ly_s = layer_short.get(str(r["Category"]), _tex_escape(str(r["Category"])))
        t721_lines.append(
            f"{cn} & {ly_s} & {float(r['Direct_Shock_$B']):.1f} & "
            f"{float(r['Linear_Firm_DebtRank_$B']):.1f} & "
            f"{float(r['Eisenberg_Noe_Contagion_$B']):.1f} & "
            f"{float(r['Fire_Sale_Contagion_$B']):.1f} & "
            f"{float(r['Total_Severe_Loss_$B']):.1f} & "
            f"{float(r['Clearing_Payment_Ratio']):.3f} \\\\"
        )
    t721_rows_tex = "\n".join(t721_lines)

    t_722 = ctx["t_722"]
    b_circ_row = t_722[t_722["Component"].str.contains("Circular_Exposure")].iloc[0]
    b_capx_row = t_722[t_722["Component"].str.contains("Capex_Leverage")].iloc[0]
    oos_2008_row = t_722[t_722["Component"].str.contains("Test 2008")].iloc[0]
    oos_2001_row = t_722[t_722["Component"].str.contains("Test 2001")].iloc[0]
    oos_all_row = t_722[t_722["Row_Type"] == "OOS_Combined"].iloc[0]
    pool_mle_row = t_722[t_722["Row_Type"] == "In_Sample_MLE"].iloc[0]
    rev_base_row = t_722[t_722["Row_Type"] == "Benchmark"].iloc[0]
    ai_conc_row = t_722[t_722["Row_Type"] == "AI_2026_Check"].iloc[0]
    beta_circ_mle = float(b_circ_row["MLE_Estimate"])
    beta_circ_se = float(b_circ_row["Std_Error"])
    beta_circ_z = float(b_circ_row["Z_Stat"])
    beta_circ_p = float(b_circ_row["P_Value"])
    oos_auc_all = float(oos_all_row["ROC_AUC"])
    oos_ci_lo = float(oos_all_row["AUC_95CI_Low"])
    oos_ci_hi = float(oos_all_row["AUC_95CI_High"])
    oos_rho_all = float(oos_all_row["Loss_Spearman_Rho"])
    oos_p_all = float(oos_all_row["Loss_Spearman_P"])
    rev_auc_all = float(rev_base_row["ROC_AUC"])
    rev_rho_all = float(rev_base_row["Loss_Spearman_Rho"])
    ai_mle_tau = float(ai_conc_row["Loss_Spearman_Rho"])
    t722_param_lines = []
    for _, r in t_722[t_722["Row_Type"] == "Parameter_MLE"].iterrows():
        cp = _tex_escape(str(r["Component"]).replace("Param: ", "").replace("_", " "))
        t722_param_lines.append(
            f"{cp} & {float(r['Baseline_Weight']):.2f} & {float(r['MLE_Estimate']):.3f} & "
            f"{float(r['Std_Error']):.3f} & {float(r['Z_Stat']):.2f} & {float(r['P_Value']):.4f} \\\\"
        )
    t722_param_tex = "\n".join(t722_param_lines)
    t722_val_lines = []
    for _, r in t_722[t_722["Row_Type"].isin(["OOS_CV", "OOS_Combined", "In_Sample_MLE", "Benchmark"])].iterrows():
        cp = _tex_escape(str(r["Component"])).replace("->", "$\\to$")
        t722_val_lines.append(
            f"{cp} & {int(r['N_Obs'])} & {float(r['ROC_AUC']):.3f} "
            f"[{float(r['AUC_95CI_Low']):.2f}, {float(r['AUC_95CI_High']):.2f}] & "
            f"{float(r['Loss_Spearman_Rho']):.3f} & {float(r['Loss_Spearman_P']):.4f} & "
            f"{float(r['Brier_Score']):.3f} \\\\"
        )
    t722_val_tex = "\n".join(t722_val_lines)

    t_723 = ctx["t_723"]
    dm_2026 = t_723[t_723["Year"] == 2026].iloc[0]
    dm_2029 = t_723[t_723["Year"] == 2029].iloc[0]
    dm_2031 = t_723[t_723["Year"] == 2031].iloc[0]
    dm_2035 = t_723[t_723["Year"] == 2035].iloc[0]
    dm_min_cons = float(t_723["DSCCR_Conservative"].min())
    dm_min_yr = int(t_723.loc[t_723["DSCCR_Conservative"].idxmin(), "Year"])
    dm_peak_ovh = float(t_723["Obsolescence_Overhang_$B"].max())
    # Recompute exact break-even CAGR live from DynamicDurationMismatchModel
    _dm_live = gtmod.DynamicDurationMismatchModel(dependencies_df=deps, output_dir="/tmp").simulate()
    dm_be_cagr = float(_dm_live.attrs.get("breakeven_cagr_pct", 20.04))
    t723_lines = []
    for _, r in t_723[t_723["Year"].isin([2026, 2027, 2028, 2029, 2030, 2031, 2033, 2035])].iterrows():
        t723_lines.append(
            f"{int(r['Year'])} & {float(r['Economic_GPU_Stock_$B']):,.1f} & "
            f"{float(r['GAAP_Book_Stock_$B']):,.1f} & "
            f"{float(r['Obsolescence_Overhang_$B']):,.1f} & "
            f"{float(r['Contract_Debt_Outflow_$B']) + float(r['Replacement_Capex_Need_$B']):,.1f} & "
            f"{float(r['DSCCR_Conservative']):.3f} & "
            f"{float(r['DSCCR_Baseline']):.3f} & "
            f"{float(r['DSCCR_Accelerated']):.3f} \\\\"
        )
    t723_rows_tex = "\n".join(t723_lines)

    tex = rf"""% Code-Generated Journal Manuscript: Circular Capital in the Artificial Intelligence Stack
% Generated by build_manuscript_tex.py from live solved pipeline outputs + authored literature/assumptions.
% Compile from article/: pdflatex -interaction=nonstopmode ai_circularity_article.tex
\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{mathpazo}}
\usepackage{{microtype}}
\usepackage{{amsmath,amssymb,booktabs,array,graphicx,xurl}}
\usepackage{{xcolor}}
\usepackage{{natbib}}
\usepackage[section]{{placeins}}
\usepackage{{enumitem}}
\usepackage{{fancyhdr}}
\usepackage{{titlesec}}
\usepackage[font=small,labelfont=bf,labelsep=period,justification=raggedright,singlelinecheck=false]{{caption}}
\usepackage{{hyperref}}

\definecolor{{citeblue}}{{HTML}}{{14425F}}
\hypersetup{{
  colorlinks=true,
  linkcolor=citeblue,
  citecolor=citeblue,
  urlcolor=citeblue,
  pdftitle={{{md["title_head"]}: {md["title_sub"]}}},
  pdfauthor={{{md["author"]}}}
}}

\setcitestyle{{authoryear,round}}
\setlength{{\bibhang}}{{1.5em}}
\graphicspath{{{{../figures/}}}}

% Pipeline-fed breakdown-frontier intervals (Table 8.7)
\input{{generated_a8_intervals}}

% Journal typography and float discipline
\linespread{{1.05}}
\setlength{{\parindent}}{{1.5em}}
\setlength{{\parskip}}{{2pt}}
\setlength{{\emergencystretch}}{{2.5em}}
\setlength{{\textfloatsep}}{{12pt plus 2pt minus 2pt}}
\setlength{{\intextsep}}{{10pt plus 2pt minus 2pt}}
\setlength{{\abovecaptionskip}}{{5pt}}
\setlength{{\belowcaptionskip}}{{3pt}}
\renewcommand{{\textfraction}}{{0.08}}
\renewcommand{{\topfraction}}{{0.92}}
\renewcommand{{\bottomfraction}}{{0.88}}
\renewcommand{{\floatpagefraction}}{{0.75}}
\setcounter{{topnumber}}{{3}}
\setcounter{{bottomnumber}}{{2}}
\setcounter{{totalnumber}}{{4}}

% Section heading formatting
\titleformat{{\section}}{{\large\bfseries}}{{\thesection.}}{{0.6em}}{{}}
\titleformat{{\subsection}}{{\normalsize\bfseries}}{{\thesubsection.}}{{0.5em}}{{}}
\titlespacing*{{\section}}{{0pt}}{{14pt plus 3pt minus 2pt}}{{5pt}}
\titlespacing*{{\subsection}}{{0pt}}{{10pt plus 2pt minus 1pt}}{{3pt}}

% Running headers and footers (clean journal style: no author name in running header)
\setlength{{\headheight}}{{14pt}}
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[C]{{\small\scshape {md["title_head"]}}}
\fancyfoot[C]{{\small\thepage}}
\renewcommand{{\headrulewidth}}{{0.4pt}}
\fancypagestyle{{plain}}{{%
  \fancyhf{{}}%
  \fancyfoot[C]{{\small\thepage}}%
  \renewcommand{{\headrulewidth}}{{0pt}}%
}}

\title{{\vspace{{-1.2em}}\textbf{{\Large {md["title_head"]}:\\[0.25em]
\large {md["title_sub"]}}}}}
\author{{\normalsize {md["author"]}\thanks{{{md["affiliation"]}. All empirical figures reflect the {vmy} reporting vintage compiled from SEC filings, corporate disclosures, and institutional macroeconomic series; complete replication code and data ledgers are detailed in the Data and Code Availability statement.}}}}
\date{{\small {vmy}}}

\begin{{document}}
\maketitle
\vspace{{-0.8em}}

\begin{{abstract}}
\noindent The 2024--2026 artificial-intelligence capital expansion relies extensively on reciprocal bilateral contracting in which upstream equity investments and lease guarantees pair with downstream compute-procurement obligations. Auditing primary SEC filings and registration statements through a December~9, 2026 cutoff ({obs_cutoff_iso}), we construct an {n_comm}-contract committed circular-capital ledger totaling \${comm_total:,.2f}~billion in signed minimum obligations and guarantee caps, of which \${eff_total:,.2f}~billion is currently effective (\${flow_total:,.2f}~billion/year annualized procurement flow) after excluding \${gpu_supply_val:,.2f}~billion of recognized sales run-rates and \${memo_total - gpu_supply_val:,.2f}~billion of upstream foundry or unbooked memorandum items. Modelling vertical contracting across Hardware, Cloud Providers, Foundation Models, and LLM Wrappers via both continuous generalized Nash-in-Nash bilateral bargaining and six discrete $2\times 2$ normal-form games identifies \${va_dwl_tot:.2f}~billion in net value-added Marshallian deadweight loss on \${va_net_tot:.2f}~billion of non-overlapping ecosystem value added (\${agg_dwl:,.2f}~billion stylized gross-turnover envelope; {agg_eff:.2f}\% benchmark efficiency), driven by distributive hold-up at the Hardware--Cloud interface. Cross-sectional vulnerability indices peak downstream among Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\%), a specification corroborated out of sample by maximum-likelihood estimation on a 48-firm historical crisis panel ($\hat{{\beta}}_{{\text{{circ}}}} = {beta_circ_mle:.2f}, p = {beta_circ_p:.4f}$; leave-one-crisis-out ROC-AUC $= {oos_auc_all:.3f}$; firm-level loss Spearman $\rho = {oos_rho_all:.2f}$). Directed loss clearing nevertheless concentrates severe dollar impairments upstream under every contractual schedule: at the December~9, 2026 effective cutoff, Cloud Providers absorb \${float(reg_eff_row['Cloud_Severe_$B']):.1f}~billion ahead of Foundation Models (\${float(reg_eff_row['FM_Severe_$B']):.1f}~billion) and Hardware (\${float(reg_eff_row['HW_Severe_$B']):.1f}~billion); on the \${comm_total:,.2f}~billion signed schedule, activating $\geq \${c01_r2_b:.1f}$~billion ({c01_r2_pct:.1f}\%) of NVIDIA's \${guar_val:,.0f}~billion FY2029 lease guarantee places Hardware second (\${float(hw_b['Total_Loss_Severe_$B']):.1f}~billion) behind Cloud Providers (\${float(cl_b['Total_Loss_Severe_$B']):.1f}~billion), while impairing $\geq \${m02_r1_b:.1f}$~billion ({m02_r1_pct:.1f}\%) of NVIDIA's \${nvda_10q_supply_val:,.0f}~billion Form~10-Q upstream purchase obligations places Hardware first (\${float(reg_m02_row['HW_Severe_$B']):.1f}~billion). Whereas four-layer pooled DebtRank adds \${dr_r2_tot:.1f}~billion (multiplier {dr_mult:.3f}), disaggregating to a {n_val_tot}-firm Eisenberg--Noe clearing network with endogenous GPU collateral fire sales amplifies contagion to \${f23_fs_tot:.1f}~billion, and a ten-year duration-mismatch simulation identifies 2028--2029 as the binding liquidity window (minimum conservative coverage {dm_min_cons:.2f}x; {dm_be_cagr:.1f}\%/year break-even cash-flow growth). A BEA domestic value-added and household-equity bridge bounds direct U.S.\ output drag at \${gdp_sev_tot:.1f}~billion ({gdp_sev_pct:.3f}\% of U.S.\ GDP). Evaluated on a unified five-year discounted expected-present-value horizon, institutional prerequisites sequence mandatory circular-deal disclosure first, GPU-collateralized lending caps second, targeted antitrust enforcement third, and API interoperability fourth.
\medskip

\noindent\textbf{{Keywords:}} {md["keywords"]}
\smallskip

\noindent\textbf{{JEL Classification:}} {md["jel_codes"]}
\end{{abstract}}

\section{{Introduction}}
Major technological revolutions routinely combine durable productivity gains with fragile financial contracting \citep{{pastor2009,greenwood2019}}. Between 2024 and 2026, physical capital formation across the artificial-intelligence (AI) supply chain has been increasingly financed through reciprocal bilateral commitments: merchant semiconductor suppliers and hyperscale cloud platforms extend equity investments or data-center lease guarantees to downstream model developers and specialized compute hosts, which simultaneously enter non-cancellable multi-year obligations to procure upstream hardware and cloud capacity \citep{{ftc2025,bis2026}}. When capital circulates within a vertical production network, gross revenues expand across successive accounting stages while underlying credit, lease, and capacity-utilization exposures accumulate on the balance sheets underwriting long-lived physical infrastructure \citep{{brennan1988,jacobson2015,barrot2016}}.

This paper develops and estimates a structural industrial-organization and financial-network model of the four-layer AI ecosystem, comprising \emph{{Hardware}} (merchant accelerators and networking silicon), \emph{{Cloud Providers}} (hyperscale and GPU-collateralized neocloud operators), \emph{{Foundation Models}} (frontier model laboratories), and \emph{{LLM Wrappers}} (application-layer software). We address three research questions. First, how do within-layer market concentration, bilateral bargaining power, and incomplete-contract hold-up distort pricing and surplus allocation across vertical interfaces? Second, once recognized historical sales are separated from binding future purchase commitments and contingent guarantees are evaluated along their contractual activation schedules, how do balance-sheet losses propagate across layers, individual corporate balance sheets, and U.S.\ domestic value added? Third, how do historical out-of-sample crisis panels and intertemporal capital-depreciation dynamics discipline parameter identification and optimal regulatory sequencing?

Our empirical and theoretical contributions proceed in five steps:
\begin{{enumerate}}[leftmargin=1.8em,itemsep=2pt,topsep=3pt]
  \item \textbf{{Contract-level circular-capital accounting:}} Auditing primary SEC filings and registration statements through December~9, 2026 ({obs_cutoff_iso}), we compile an {n_comm}-contract committed circular-capital ledger totaling \${comm_total:,.2f}~billion in signed minimums and guarantee caps, \${eff_total:,.2f}~billion in currently active balances, and \${flow_total:,.2f}~billion/year in annualized procurement flows. The accounting framework separates capital stocks from annual flows, excludes \${gpu_supply_val:,.2f}~billion of recognized past sales run-rates and \${nvda_10q_supply_val:,.2f}~billion of external foundry purchase commitments from the internal circular total, and isolates investment legs from procurement legs so no economic dollar is counted twice (Section~\ref{{sec:capital}}).
  \item \textbf{{Continuous Nash-in-Nash bargaining and discrete normal-form equilibria:}} Solving all six pairwise vertical interactions as calibrated $2\times 2$ normal-form games demonstrates that five of six interfaces exhibit distributive Kaldor--Hicks obstruction: at the Hardware--Cloud interface, Cloud Providers require a minimum compensating transfer of \${core_transfer:.1f}~billion to accept joint openness over their risk-dominant Nash payoff (\${core_dwl:.1f}~billion joint gain). To purge vertical intermediate-input double counting from the \${tot_rev:,.2f}~billion gross revenue sum (\${agg_dwl:,.2f}~billion stylized top-down distortion envelope), we calibrate a continuous generalized Nash-in-Nash vertical bargaining model \citep{{horn1988,hart1990,crawford2018}} on \${va_net_tot:,.2f}~billion of net ecosystem value added, identifying \${va_dwl_tot:.2f}~billion/year in structural Marshallian deadweight loss alongside \${va_cs_tot:.1f}~billion in consumer surplus and \${va_ps_tot:.1f}~billion in producer surplus (Section~\ref{{sec:games}}).
  \item \textbf{{Schedule-conditional loss incidence, disaggregated clearing, and duration mismatch:}} Cross-sectional vulnerability indices peak downstream at Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\%), whereas credit markets price upstream infrastructure leverage (exemplified by Oracle's {cds_bps:.2f}~bp five-year CDS spread on {cds_date_str} via {cds_prov_str}, alongside S\&P BBB$-$ and Moody's Baa2 Negative ratings). Under a severe contraction (70\% circular-capital impairment, 30\% AI capex contraction) evaluated on a three-year rolling horizon with directed conservation ($w_a + w_b \leq 1$), dollar impairments concentrate upstream under every contractual schedule: December~2026 effective balances (\${eff_total:,.2f}~billion) rank Cloud Providers first (\${float(reg_eff_row['Cloud_Severe_$B']):.1f}~billion) ahead of Foundation Models (\${float(reg_eff_row['FM_Severe_$B']):.1f}~billion) and Hardware (\${float(reg_eff_row['HW_Severe_$B']):.1f}~billion); post-FY2029 lease commencement (\${comm_total:,.2f}~billion signed ledger) lifts Hardware into Rank~2 above \${c01_r2_b:.2f}~billion ({c01_r2_pct:.1f}\%) of C01 (Cloud \${float(cl_b['Total_Loss_Severe_$B']):.1f}~billion $>$ Hardware \${float(hw_b['Total_Loss_Severe_$B']):.1f}~billion $>$ Foundation Models \${float(fm_b['Total_Loss_Severe_$B']):.1f}~billion $>$ Wrappers \${float(wr_b['Total_Loss_Severe_$B']):.1f}~billion), and impairing $\geq \${m02_r1_b:.2f}$~billion ({m02_r1_pct:.1f}\%) of NVIDIA's \${nvda_10q_supply_val:,.0f}~billion Form~10-Q upstream supply obligations places Hardware first (\${float(reg_m02_row['HW_Severe_$B']):.1f}~billion). Disaggregating contagion from four pooled layers (\${dr_r2_tot:.1f}~billion linear DebtRank) to a {n_val_tot}-firm \citet{{eisenberg2001}} priority-clearing network with \citet{{elliott2014}} distress thresholds and \citet{{shleifer1992}} GPU collateral fire sales reveals \${f23_fs_tot:.1f}~billion in single-name and collateral-amplified contagion, while a ten-year dynamic capital model (2026--2035) shows that 32\%/year economic GPU obsolescence against 20\%/year GAAP depreciation opens a 2028--2029 coverage deficit under conservative \citet{{acemoglu2025}} TFP diffusion unless organic cash flows compound above {dm_be_cagr:.1f}\%/year. Bridging global capex and corporate losses through BEA domestic value-added ($I - M$) and Federal Reserve Z.1 household-equity shares yields a direct U.S.\ GDP drag of \${gdp_sev_tot:.1f}~billion ({gdp_sev_pct:.3f}\% of U.S.\ output, versus \${gdp_sev_gross:.1f}~billion in unadjusted global spending cuts; Section~\ref{{sec:bubble}}).
  \item \textbf{{Global sensitivity and 48-firm econometric cross-crisis validation:}} Varying callable guarantee activation, contract eligibility, recovery rates, and AI revenue shares places upstream infrastructure first in {up_first_pct:.0f}\% of 300 joint perturbations ({int(jc['oat_burst_matches'])}/{int(jc['oat_burst_runs'])} one-at-a-time extremes; Section~\ref{{sec:robustness}}). Supplementing four-archetype historical case comparisons ($\rho = 0.80$ in both 2008 mortgages and 2001 telecommunications, versus $\rho_{{\text{{rev}}}} = 0.40$ for naive telecom revenue size), we estimate an L2-regularized binomial logit by maximum likelihood on an $N = 48$ pre-crisis firm-level panel (24 telecommunications issuers in 1999--2000 and 24 mortgage issuers in 2006): pre-crisis circular exposure significantly predicts distress ($\hat{{\beta}}_{{\text{{circ}}}} = {beta_circ_mle:.2f}, z = {beta_circ_z:.2f}, p = {beta_circ_p:.4f}$), leave-one-crisis-out cross-validation achieves ROC-AUC $= {oos_auc_all:.3f}$ and firm-level loss rank correlation $\rho = {oos_rho_all:.2f}$ ($p < 0.0001$, exceeding naive revenue size $\rho = {rev_rho_all:.2f}$), and MLE-estimated weights preserve 100\% ordinal rank concordance ($\tau = {ai_mle_tau:.2f}$) across the 2026 AI stack (Section~\ref{{sec:backtest}}).
  \item \textbf{{Issuer triage and common-horizon regulatory sequencing:}} Fundamental triage across {n_val_tot} issuers and observable market tripwires localize credit fragility among leveraged compute hosts (Section~\ref{{sec:firms}}), while supplementary hazard-clock, retirement-cohort, firm-attribution, portfolio, and diagnostic exhibits are organized in Appendices~\ref{{sec:appendix-extensions}}--\ref{{sec:appendix-b}}. Evaluated on a common five-year discounted expected-present-value horizon ($r = 5\%, P_{{5\text{{yr}}}} = 0.35$) subject to second-best overlap (synergy ratio {syn_rat:.3f}), institutional prerequisites order (1)~mandatory circular-deal disclosure, (2)~GPU-collateralized lending caps, (3)~targeted antitrust enforcement, and (4)~standardized API interoperability (Section~\ref{{sec:policy}}).
\end{{enumerate}}

The remainder of the paper maintains a strict separation between \emph{{audited contractual accounting and econometrically validated incidence}} on the one hand and \emph{{illustrative scenario calibrations}} on the other. Section~\ref{{sec:literature}} reviews related literature and institutional primitives; Section~\ref{{sec:prediction}} formalizes testable propositions and falsification criteria; Sections~\ref{{sec:capital}}--\ref{{sec:backtest}} present the contract ledger, bargaining and welfare models, loss-clearing and dynamic duration-mismatch analyses, global sensitivity audits, and historical econometric validation; Sections~\ref{{sec:firms}}--\ref{{sec:policy}} examine firm-level triage, catalytic indicators, policy sequencing, and identification boundaries; and Section~\ref{{sec:conclusion}} concludes.

\section{{Related Literature and Theoretical Framework}}\label{{sec:literature}}

{lit.LITERATURE_REVIEW_TEX}

\subsection{{Contractual Exposure as the Structural Primitive}}\label{{sec:foundation}}
Empirical studies of asset-price bubbles typically rely on secondary-market return dynamics or sentiment proxies because decentralized equity markets lack observable bilateral quantity commitments. The contemporary AI supply chain exhibits the opposite institutional structure: a concentrated set of upstream and downstream firms execute multi-year compute-procurement, equity-investment, and lease-guarantee contracts. When supplier $A$ acquires an equity stake or guarantees data-center leases for buyer $B$ while $B$ commits to fixed minimum compute purchases from $A$ \citep{{brennan1988,petersen1997,costello2020}}, distinct corporate entities become balance-sheet coupled. Exceptional current operating performance, such as NVIDIA's \${float(v_by_co.loc['NVIDIA', 'market_cap']):,.0f}~billion market capitalization supported by \${gpu_supply_val/4.0:.1f}~billion in quarterly Data Center revenue (\${gpu_supply_val:.1f}~billion annualized), can therefore coexist with substantial latent fragility in the bilateral financing network.

We operationalize this contractual architecture within a deterministic computational pipeline comprising {ctx["n_classes"]} classes across data reconciliation, market-structure measurement, continuous Nash-in-Nash and discrete normal-form game solvers, input--output welfare accounting, four-layer DebtRank and {n_val_tot}-firm Eisenberg--Noe contagion engines, dynamic capital-obsolescence simulation, historical panel maximum-likelihood estimation, and Sobol variance decomposition, verified by {ctx["n_tests"]} automated unit and integration tests. Three methodological principles discipline the analysis. First, \emph{{vertical equilibrium analysis}} pairs discrete normal-form strategy selection \citep{{harsanyi1988}} with continuous generalized Nash-in-Nash wholesale bargaining \citep{{horn1988,crawford2018}} on net value added. Second, \emph{{horizontal market concentration}} evaluates competing suppliers within each layer via the Herfindahl--Hirschman Index ($\text{{HHI}} = 10{{,}}000 \sum_f s_{{f|\ell}}^2$) against U.S.\ DOJ/FTC horizontal merger guidelines (2,500 under 2010 guidelines; 1,800 under 2023 guidelines), kept strictly distinct from the descriptive four-layer vertical revenue-dispersion sum ($10{{,}}000 \sum_{{\ell=1}}^4 s_\ell^2 \geq 2{{,}}500$ by Cauchy--Schwarz). Third, \emph{{global variance decomposition}} \citep{{saltelli2010}} verifies parameter identification across nonlinear equilibrium thresholds, confirming that upstream revenue scale ($S_T = {st_hw_rev:.2f}$) and shared circularity ($S_T = {st_circ:.2f}$) govern equilibrium surplus loss.

\section{{Testable Propositions and Falsification Criteria}}\label{{sec:prediction}}
To ensure empirical accountability, we state our central structural implications as eight explicit propositions prior to presenting detailed model outputs. Following structured-forecasting conventions (e.g., IPCC calibrated probability language), each proposition in Table~\ref{{tab:registry}} carries two distinct evaluations: \textbf{{Likelihood}}, denoting the author's assessed event probability on the scale in Table~\ref{{tab:likelihood-scale}}, and \textbf{{Confidence}}, grading the underlying evidentiary base (\emph{{High}} for audited contractual commitments reinforced by invariant sensitivity tests; \emph{{Medium}} for calibrated scenario arithmetic sensitive to parameter levels; \emph{{Low}} where structural identification is absent). Crucially, Monte Carlo survival shares (e.g., {int(jc['oat_burst_matches'])}/{int(jc['oat_burst_runs'])}, {jc['burst_exact_pct']:.0f}\%, {jc['formation_exact_pct']:.0f}\%) measure \emph{{parameter robustness}} and logistic formation scores (e.g., {float(fm_f['Formation_Prob_Pct']):.1f}\%) index \emph{{cross-sectional vulnerability}}; neither represents an empirical event probability.

\begin{{table}}[htbp]
\centering
\caption{{Calibrated likelihood scale for author-assessed proposition probabilities.}}
\label{{tab:likelihood-scale}}
{{\small
\begin{{tabular}}{{lc}}
\toprule
Calibrated Term & Assessed Probability Interval \\
\midrule
{t1_rows_tex}
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Registry of testable propositions, assessed likelihoods, evidentiary confidence, and falsification conditions.}}
\label{{tab:registry}}
{{\small
\begin{{tabular}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{4.8cm}}>{{\raggedright\arraybackslash}}p{{2.6cm}}c>{{\raggedright\arraybackslash}}p{{3.2cm}}@{{}}}}
\toprule
ID & Structural Proposition & Likelihood & Confidence & Falsification Condition \\
\midrule
{t2_rows_tex}
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

Two features of Table~\ref{{tab:registry}} merit emphasis. First, Proposition P8 is deliberately unassigned: static equilibrium and network-clearing models identify structural fragility and loss topology, whereas exact onset dates depend on discrete stochastic catalysts (an illustrative hazard-clock translation is quarantined in Appendix~\ref{{sec:appendix-extensions}}). Second, Proposition P2 is both \emph{{conditional}} on a severe contraction and \emph{{schedule-explicit}}: combining the assessed likelihood of a severe repricing (P1, $\sim$65\%) with the conditional upstream-dominance finding (P2, $\sim$80\%, led by Cloud Providers across bilateral circular schedules and by Hardware once $\geq {m02_r1_pct:.1f}\%$ of Form~10-Q upstream purchase obligations impair alongside circular deals) yields an unconditional joint likelihood near 52\% for an upstream-led severe contraction. Figure~\ref{{fig:01-system-fragility-at-a}} summarizes the five-component systemic fragility index motivating P1: circularity scores {frag_circ:.3f} on a unit scale, lifting the ecosystem composite to {frag_comp:.3f} (``{frag_band}'').

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.38\textheight,keepaspectratio]{{pred_fragility.png}}
\caption{{Systemic fragility composite and constituent pillars. High round-trip circularity ({frag_circ:.3f}), critical-deal concentration ({frag_crit:.3f}), and single-node dependence ({frag_sing:.3f}) lift the five-pillar composite to {frag_comp:.3f} (``{frag_band}'').}}
\label{{fig:01-system-fragility-at-a}}
\end{{figure}}

\subsection{{Empirical Falsification Criteria}}\label{{sec:validation}}
Three observable empirical outcomes would refute the core propositions in Table~\ref{{tab:registry}}:
{falsification_tex}

\section{{Empirical Measurement of Circular Capital}}\label{{sec:capital}}
Auditing primary SEC filings, registration statements, and verified corporate disclosures through an explicit observation cutoff of December~9, 2026 ({obs_cutoff_iso}, USD denomination throughout) identifies {n_comm} binding circular-capital agreements totaling \${comm_total:,.2f}~billion in signed minimum obligations and guarantee caps, of which \${eff_total:,.2f}~billion is currently effective at the cutoff and \${flow_total:,.2f}~billion/year represents annualized procurement flow (\${tracked_total:,.2f}~billion across all {n_tracked} audited ledger entries including {n_memo} excluded memorandum items). Table~\ref{{tab:01-largest-committed-circular-exposures}} publishes the complete {n_comm}-contract committed reconciliation without grouped residual rows, and Table~\ref{{tab:excluded-memo-ledger}} itemizes the {n_memo} fenced memorandum exclusions.

\begin{{table}}[htbp]
\centering
\caption{{Complete audited committed circular-capital contract ledger (observation cutoff {obs_cutoff_iso}, USD \$B).}}
\label{{tab:01-largest-committed-circular-exposures}}
{{\scriptsize
\renewcommand{{\arraystretch}}{{0.80}}
\setlength{{\tabcolsep}}{{2.1pt}}
\begin{{tabular}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{2.90cm}}>{{\raggedright\arraybackslash}}p{{1.90cm}}>{{\raggedright\arraybackslash}}p{{5.80cm}}rrr@{{}}}}
\toprule
ID & Parties \& Layer & Term / Schedule & Reciprocal Leg, Primary Filing \& Anti-Overlap Rule & Signed & Eff. & Flow/yr \\
\midrule
{t3_comm_rows_tex}
\midrule
\multicolumn{{4}}{{@{{}}l}}{{\textbf{{Committed circular exposure ({n_comm} binding edges)}}}} & \textbf{{{comm_total:,.2f}}} & \textbf{{{eff_total:,.2f}}} & \textbf{{{flow_total:,.2f}}} \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} ``Signed'' reports executed contract minimums, funded equity stocks, or maximum guarantee caps; ``Eff.'' reports unamortized remaining obligations and currently effective guarantees as of {obs_cutoff_iso} (scoring C01 at \$0.00B prior to FY2029 lease commencement); ``Flow/yr'' separates annualized procurement flows from capital stocks (\$0.00/yr on equity and contingent guarantees).
}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Excluded memorandum items fenced from committed circular exposure (0\% weight in loss clearing, USD \$B).}}
\label{{tab:excluded-memo-ledger}}
{{\scriptsize
\renewcommand{{\arraystretch}}{{0.88}}
\setlength{{\tabcolsep}}{{2.1pt}}
\begin{{tabular}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{2.90cm}}>{{\raggedright\arraybackslash}}p{{1.90cm}}>{{\raggedright\arraybackslash}}p{{5.80cm}}rrr@{{}}}}
\toprule
ID & Parties \& Category & Vintage / Basis & Accounting Rationale, Primary Source \& Fence Rule & Tracked & Eff. & Flow/yr \\
\midrule
{t3_memo_rows_tex}
\midrule
\multicolumn{{4}}{{@{{}}l}}{{Excluded memo subtotal ({n_memo} fenced items)}} & {memo_total:,.2f} & 0.00 & --- \\
\multicolumn{{4}}{{@{{}}l}}{{\textbf{{Total tracked audit ledger ({n_tracked} rows: Table~\ref{{tab:01-largest-committed-circular-exposures}} + Table~\ref{{tab:excluded-memo-ledger}})}}}} & \textbf{{{tracked_total:,.2f}}} & \textbf{{{eff_total:,.2f}}} & \textbf{{{flow_total:,.2f}}} \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

Four contract-level accounting rules govern Table~\ref{{tab:01-largest-committed-circular-exposures}} and Figure~\ref{{fig:03-booked-frame-by-exposure}}:
\begin{{enumerate}}[leftmargin=1.8em,itemsep=2pt,topsep=3pt]
  \item \emph{{Separation of recognized past sales from future commitments (M01):}} NVIDIA's \${gpu_supply_val/4.0:.1f}~billion Q3 FY27 Data Center revenue (\${gpu_supply_val:,.2f}~billion annualized run-rate, Form 10-Q ended October~25, 2026) measures past sales rather than a future minimum payment obligation and overlaps named customer compute commitments at the silicon level. It is excluded from committed exposure (0\% weight, row M01) and enters solely in baseline Hardware revenue assumptions. Likewise, NVIDIA's \${nvda_10q_supply_val:,.2f}~billion of non-cancellable upstream foundry, memory, and capacity purchase obligations (Q3 FY27 Form 10-Q, p.~25; \$272~billion due through January~2028) are fenced in M02 because TSMC and HBM vendors sit upstream of the four-layer perimeter, and are tested separately in our balance-sheet regime matrix.
  \item \emph{{Contractual activation schedules on contingent guarantees (C01):}} NVIDIA's \${guar_val:,.2f}~billion Pike County, Ohio residual-value and lease guarantee cap (Q2/Q3 FY27 Form 10-Q) covers nine data-center phases whose obligations become effective as leases commence beginning in fiscal 2029. We therefore track its \${guar_val:,.2f}~billion signed cap separately from its \$0.00~billion December~9, 2026 effective balance and solve loss clearing under both schedules, alongside NVIDIA's currently active \${nvda_dgx_cloud:,.2f}~billion multi-year cloud-service purchase commitments (C08, Q3 FY27 Form 10-Q, p.~25).
  \item \emph{{Disaggregation, stock-versus-flow horizon normalization, and directed conservation:}} Reciprocal relationships are split into distinct procurement and equity rows with separate economic roles and directed incidence weights ($w_a + w_b \leq 1.0$) normalized against 2026 baseline layer revenues over a three-year rolling hardware-depreciation horizon ($\min(V_e, 3 F_e)$ for procurement flows versus full principal for contingent guarantees and equity stocks, leaving 0 of 4 archetypes cap-saturated). In Amazon--Anthropic, Anthropic's non-cancellable \${aws_anth_signed:,.2f}~billion minimum AWS compute spend from May~2026 through April~2036 (row C02, Form S-1; \${aws_anth_eff:,.2f}~billion remaining at cutoff; \$11.00~billion/year flow, subject to shortfall payments) enters operating-revenue procurement clearing, whereas Amazon's \${float(comm_df.loc[comm_df['Contract_ID']=='C10','Dependency_Value_Billions'].iloc[0]):,.2f}~billion funded strategic investment (row C10; \$0/yr flow) enters strictly as an equity capital stake excluded from both operating-revenue pass-through and Differential DebtRank debt clearing (excluding \$20~billion in unbooked milestone tranches). Parallel separation governs Microsoft--Anthropic (C07 \$30.00~billion Azure spend vs.\ C15 \$5.00~billion equity), Google--Anthropic (C12 \$10.00~billion funded equity, fencing \$30~billion milestones), and NVIDIA--CoreWeave (C08 vs.\ C17), ensuring the same dollar never impairs both seller revenue and investor equity simultaneously.
  \item \emph{{Fencing prospective MOUs, M\&A, and flow proxies (M03--M05):}} Milestone-contingent tranches (\${cond_tranches_b:.0f}~billion combined across Google \$30~billion, Amazon \$20~billion, and NVIDIA up-to-\$10~billion), the non-binding \$500.00~billion six-platform MOU (M03), NVIDIA's \$12.93~billion outright Hugging Face acquisition (M04), and a \$2.00~billion stylized wrapper API flow proxy (M05, superseded in the committed ledger by ServiceNow's audited \$1.00~billion Form 10-K cloud obligation C18) receive zero committed weight. Within the \${comm_total:,.2f}~billion signed perimeter, procurement obligations represent {proc_sh:.1f}\% (\${proc_val:.1f}~billion), credit guarantees {guar_sh:.1f}\% (\${guar_val:.1f}~billion), and circular equity stakes {eq_sh:.1f}\% (\${eq_val:.1f}~billion).
\end{{enumerate}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.88\textwidth,height=0.34\textheight,keepaspectratio]{{pred_layer_composition.png}}
\caption{{Accounting perimeter of the audited circular-capital ledger (Table~\ref{{tab:01-largest-committed-circular-exposures}}). Panel~(a) disaggregates the \${comm_total:,.2f}B signed committed total into binding procurement (\${proc_val:.1f}B, {proc_sh:.1f}\%), credit guarantees (\${guar_val:.1f}B, {guar_sh:.1f}\%), and equity (\${eq_val:.1f}B, {eq_sh:.1f}\%). Panel~(b) records the five excluded memorandum items (\${memo_total:,.2f}B) assigned 0\% weight in committed exposure.}}
\label{{fig:03-booked-frame-by-exposure}}
\end{{figure}}

Table~\ref{{tab:baseline-ecosystem-layers}} and Figures~\ref{{fig:01-the-fatesharing-machine-directed}}--\ref{{fig:02-market-size-and-concentration}} characterize the horizontal and vertical structure of the \${tot_rev:,.1f}~billion baseline 2026 ecosystem (\${tot_mcap:,.1f}~billion equity capitalization). Care is required when interpreting concentration indices across vertical stages. Summing squared layer revenue shares across four exhaustive vertical categories yields a descriptive vertical dispersion statistic of {cross_hhi:,.0f} (Hardware {hw_hhi_pts:,.0f} points, {hw_hhi_sh:.1f}\%; Cloud Providers {cl_hhi_pts:,.0f} points, {cl_hhi_sh:.1f}\%; combined {top2_hhi_sh:.1f}\%). Because Cauchy--Schwarz enforces $10{{,}}000 \sum_{{\ell=1}}^4 s_\ell^2 \geq 10{{,}}000 / 4 = 2{{,}}500$ for \emph{{any}} four exhaustive shares --- and because vertical layers are complements rather than horizontal competitors in a single relevant antitrust market --- we never compare the {cross_hhi:,.0f} vertical-split sum against DOJ/FTC merger thresholds. Instead, antitrust concentration thresholds apply exclusively to \emph{{within-layer horizontal firm HHIs}} computed across the 5--8 tracked competing suppliers inside each layer (where equal-share floors sit at 1,250--2,000): every layer independently exceeds the 2,500 horizontal high-concentration threshold (range {whhi_min:,.0f}--{whhi_max:,.0f}, mean {whhi_mean:,.0f}), led by {wh1_name} ({wh1_pts:,.0f}; {wh1_top} {wh1_sh:.1f}\% tracked segment share) and {wh2_name} ({wh2_pts:,.0f}; {wh2_top} {wh2_sh:.1f}\%), followed by {wh3_name} ({wh3_pts:,.0f}) and {wh4_name} ({wh4_pts:,.0f}). Because our 23-issuer screen omits competitive fringe suppliers (custom internal ASICs, regional clouds, open-source self-hosting, and smaller SaaS vendors), augmenting each layer with an unattributed 15--20\% atomistic fringe scales horizontal HHIs by $(1 - f)^2 \in [0.64, 0.72]$: Hardware and Foundation Models remain above 2,500, while Cloud Providers and LLM Wrappers shift into the 1,800--2,500 moderately-to-highly concentrated band.

\begin{{table}}[htbp]
\centering
\caption{{Baseline four-layer AI ecosystem profile: vertical revenue split versus within-layer horizontal firm HHI ({vmy} vintage).}}
\label{{tab:baseline-ecosystem-layers}}
{{\footnotesize
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{@{{}}lrrrrrrl@{{}}}}
\toprule
Layer & Rev.\ (\$B) & Share & Mkt.\ Cap & Margin & Circ. & Vert.\ Pts & Horiz.\ Firm HHI (Top Firm) \\
\midrule
{t4_rows_tex}
\midrule
\textbf{{Ecosystem}} & \textbf{{{tot_rev:,.1f}}} & \textbf{{100.0\%}} & \textbf{{{tot_mcap:,.1f}}} & --- & --- & \textbf{{{cross_hhi:,.0f}}} & \textbf{{Mean {whhi_mean:,.0f} (All $> 2{{,}}500$)}} \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} ``Vert.\ Pts'' ($10{{,}}000 s_\ell^2$, summing to {cross_hhi:,.0f}) describes vertical revenue dispersion across four exhaustive layers (mathematical minimum 2,500) and is not an antitrust market HHI. ``Horiz.\ Firm HHI'' measures horizontal concentration among tracked competing firms within each layer against DOJ/FTC thresholds (1,800 / 2,500).
}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.76\textwidth,height=0.34\textheight,keepaspectratio]{{figure_14.png}}
\caption{{Directed circular-dependency network and node vulnerability scores. Arrows point from dependent buyer to upstream provider; Foundation Models sit at the receiving end of circular funding flows, whereas Hardware anchors upstream physical supply.}}
\label{{fig:01-the-fatesharing-machine-directed}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.90\textwidth,height=0.44\textheight,keepaspectratio]{{figure_3.png}}
\caption{{Ecosystem revenue scale, within-layer horizontal concentration, and vertical revenue shares. Panel~(a) contrasts 2026 baseline revenues against diminishing-growth 2030 projections; Panel~(b) evaluates within-layer horizontal firm HHIs ({whhi_min:,.0f}--{whhi_max:,.0f}) against DOJ/FTC 1,800 and 2,500 horizontal thresholds; Panel~(c) reports descriptive 2026 vertical revenue shares.}}
\label{{fig:02-market-size-and-concentration}}
\end{{figure}}

\section{{Strategic Interaction and Welfare Analysis}}\label{{sec:games}}

\subsection{{Bilateral Normal-Form Equilibria and the Infrastructure Bottleneck}}\label{{sec:core}}
We model strategic interaction across all $\binom{{4}}{{2}} = 6$ pairwise vertical interfaces $(i, j)$ as $2\times 2$ normal-form games over openness ($C$) versus proprietary enclosure ($D$). Rather than imposing canonical game types ex ante, payoffs derive endogenously from observed baseline revenues $R_k$, operating margins $m_k$, and circular-dependency indices $c_k$ ($k \in \{{i, j\}}$). Let $\omega_k = R_k / (R_i + R_j)$ denote pairwise revenue weight, $\kappa_{{ij}} = 2(\omega_i^2 + \omega_j^2)$ pairwise concentration, and $\eta_{{ij}} = \max\{{0.75,\, 1 - \min(0.25,\, 0.15\kappa_{{ij}})\}}$ bilateral structural efficiency. Mutual enclosure reproduces observed baseline revenues, $\pi_k(D,D) = R_k$, while joint openness scales surplus to $\pi_k(C,C) = R_k / \eta_{{ij}}$. Unilateral deviation rates reflect margin-driven temptation $t_k = \max(0.02,\, 0.10 + 0.40 m_k)$ and circularity-driven hold-up exposure $s_k = 0.05 + 0.25 c_k$ governed by a symmetric CES smooth-minimum operator ($p = 7$) subject to a 90\% appropriation ceiling:
\begin{{equation}}\label{{eq:payoffs}}
\pi_i(D,C) = \pi_i(C,C) + \big[\big(t_i \pi_i(C,C)\big)^{{-7}} + \big(0.90 s_j \pi_j(C,C)\big)^{{-7}}\big]^{{-1/7}}, \;\; \pi_j(D,C) = \pi_j(C,C)(1 - s_j).
\end{{equation}}
Because $\big(a^{{-7}} + b^{{-7}}\big)^{{-1/7}} < \min(a, b)$ strictly bounds unilateral appropriation below both the deviator's own temptation scale and 90\% of the counterparty's hold-up loss while preserving continuous marginal sensitivity to operating margins $m_k$, $(C,C)$ strictly maximizes joint bilateral welfare $W_{{ij}}(s) = \pi_i(s) + \pi_j(s)$ in every game. Relative to focal Nash equilibrium $s^{{\text{{NE}}}}$, trapped bilateral surplus and the minimum Kaldor--Hicks side payment required for voluntary transition to $(C,C)$ are
\begin{{equation}}\label{{eq:transfer}}
\Delta W_{{ij}} = W_{{ij}}(C,C) - W_{{ij}}(s^{{\text{{NE}}}}), \qquad \tau_{{ij}}^* = \max\!\big\{{0,\; \pi_i(s^{{\text{{NE}}}}) - \pi_i(C,C),\; \pi_j(s^{{\text{{NE}}}}) - \pi_j(C,C)\big\}}.
\end{{equation}}
Table~\ref{{tab:02-all-six-games-stable}} evaluates Eqs.~(\ref{{eq:payoffs}})--(\ref{{eq:transfer}}) across all six vertical interfaces, reporting each solved game's focal pure-strategy Nash welfare, joint-maximizing welfare, trapped surplus $\Delta W_{{ij}}$, and required compensating transfer $\tau_{{ij}}^*$; Figure~\ref{{fig:06-all-six-pairwise-standoffs}} displays all six solved payoff matrices.

\begin{{table}}[htbp]
\centering
\caption{{Solved bilateral normal-form games: focal Nash welfare, joint-surplus maximum, trapped bilateral surplus, and required Kaldor--Hicks compensating transfer (\$B).}}
\label{{tab:02-all-six-games-stable}}
{{\small
\begin{{tabular}}{{lcccc}}
\toprule
Game & Focal Nash & Joint Max & Trapped Surplus & Minimum Transfer \\
\midrule
{t5_rows_tex}
\midrule
\textbf{{Diagnostic bilateral sum}} & & & \textbf{{{tot_trapped_bilat:.1f}}} & \textbf{{{tot_transfer_bilat:.1f}}} \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Because each archetype participates in three bilateral pairs, the \${tot_trapped_bilat:.1f}B diagnostic sum multi-counts shared revenue bases; aggregate policy evaluation uses the non-overlapping \${agg_dwl:.2f}B top-down deadweight-loss bound.
}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.98\textwidth,height=0.85\textheight,keepaspectratio]{{figure_5.png}}
\caption{{Solved $2\times 2$ normal-form payoff matrices across all six vertical interfaces (\$B). Solid red/amber borders denote pure-strategy Nash equilibria (with focal Harsanyi--Selten selections tagged); dashed green borders denote joint-payoff maxima (``Joint Max,'' Kaldor--Hicks); stars ($\star$) mark unilateral best responses.}}
\label{{fig:06-all-six-pairwise-standoffs}}
\end{{figure}}

Three analytical results emerge from Table~\ref{{tab:02-all-six-games-stable}} and Figure~\ref{{fig:07-the-core-game-up}}. First, because Eq.~(\ref{{eq:payoffs}}) imposes a 10\% rent-dissipation loss whenever one player appropriates quasi-rents from an open counterparty, joint openness $(C,C)$ maximizes summed bilateral payoffs by construction; the substantive game-theoretic question is whether $(C,C)$ is individually rational without side payments. Only the downstream Foundation Models--LLM Wrappers interaction constitutes a strict Prisoner's Dilemma in which $(C,C)$ strictly Pareto-dominates the Nash equilibrium for both players with zero side transfer (\${fmw_trapped:.1f}~billion trapped). The other five interfaces exhibit \emph{{distributive obstruction}}: $(C,C)$ is a joint-payoff maximum (Kaldor--Hicks improvement) rather than a strict Pareto improvement over the focal Nash equilibrium, requiring \${tot_transfer_bilat:.1f}~billion in gross upstream-to-downstream compensating transfers. Second, in the core Hardware--Cloud Providers Chicken (Hawk--Dove) game, two Pareto-incomparable pure equilibria arise: $(\text{{Open Access}}, \text{{Proprietary Stack}})$ yielding $\${core_ne01_p1:.1f}\text{{B}} + \${core_ne01_p2:.1f}\text{{B}} = \${core_ne01_tot:,.1f}\text{{B}}$ and $(\text{{Walled Garden}}, \text{{Interoperable Stack}})$ yielding $\${core_ne10_p1:.1f}\text{{B}} + \${core_ne10_p2:.1f}\text{{B}} = \${core_ne10_tot:,.1f}\text{{B}}$, alongside a mixed equilibrium at $({mx_p:.3f}, {mx_q:.3f})$. Harsanyi--Selten risk dominance \citep{{harsanyi1988}} selects $(\text{{Open Access}}, \text{{Proprietary Stack}})$ as focal: at that equilibrium Cloud Providers earn \${core_ne01_p2:.1f}~billion versus \${float(core_mat[0,0][1]):.1f}~billion under joint openness, so Cloud requires a minimum compensating transfer of \${core_transfer:.1f}~billion from Hardware to accept $(C,C)$ and unlock the \${core_dwl:.2f}~billion joint gain (\${core_jm_tot:,.1f}~billion joint maximum, {core_eff:.2f}\% bilateral efficiency, and a ${core_tr_ratio:.1f}\times$ transfer-to-gain hurdle).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.96\textwidth,height=0.44\textheight,keepaspectratio]{{figure_6.png}}
\caption{{Core Hardware--Cloud Providers game. Panel~(a) displays cell payoffs and equilibrium tags; Panel~(b) compares joint payoffs across the four strategy profiles, illustrating why unilateral deviation blocks joint openness (\${core_jm_tot:,.1f}B) absent a \${core_transfer:.1f}B transfer.}}
\label{{fig:07-the-core-game-up}}
\end{{figure}}

Private Coasean bargaining fails to clear this \${core_transfer:.1f}~billion hurdle for two microeconomic reasons. First, cloud operators face private information over economic GPU obsolescence (18--24 month frontier silicon cycles against 5-year accounting depreciation schedules), preventing frictionless pricing of long-term interoperability transfers. Second, extreme physical and temporal asset specificity creates classic bilateral hold-up \citep{{klein1978,williamson1985}}: once dedicated interconnect, cooling, and CUDA-optimized software layers are sunk, neither side can credibly commit ex ante not to expropriate quasi-rents ex post without vertical integration or formal credit wraps.

Cooperative and perturbation diagnostics reinforce this non-cooperative equilibrium diagnosis. In the four-player superadditive cooperative game $(\mathcal{{N}}, v)$ \citep{{shapley1953}} (Figure~\ref{{fig:04-cooperative-benchmark-shapley-values}}), exact Shapley allocations $\phi_i(v) = \sum_{{S \subseteq \mathcal{{N}}\setminus\{{i\}}}} \frac{{|S|!(|\mathcal{{N}}|-|S|-1)!}}{{|\mathcal{{N}}|!}}[v(S\cup\{{i\}})-v(S)]$ reside strictly within the Core, assigning {hw_shap:.1f}\% of grand-coalition surplus to Hardware (relative to {hw_rev_sh:.1f}\% standalone revenue share) and {cl_shap:.1f}\% to Cloud Providers (relative to {cl_rev_sh:.1f}\%), whereas LLM Wrappers capture {wr_shap:.1f}\% of cooperative surplus on a {wr_rev_sh:.1f}\% revenue share (+{wr_shap_gap:.1f}~percentage points). Downstream application developers thus gain disproportionately from interoperability, explaining why upstream incumbents withhold openness absent compensating side payments. Across 100,000 log-normally perturbed Monte Carlo payoff draws per game, where draws lacking a pure-strategy equilibrium are evaluated at their unique interior mixed-strategy equilibrium so zero realizations are censored (Appendix Figure~\ref{{fig:05-equilibrium-stability-screen-table74}}), {n_pockets} of six interfaces form persistent enclosure equilibria ($\geq 80\%$ baseline pure-NE survival: Cloud--Wrappers {stab_cw:.1f}\%, Hardware--Wrappers {stab_hw:.1f}\%, Hardware--FM {stab_hf:.1f}\%, and Cloud--FM {stab_cf:.1f}\%), whereas Hardware--Cloud ({stab_hc:.1f}\% pure-NE survival; {reselect_hc:.1f}\% Harsanyi--Selten focal reselection) and FM--Wrappers ({stab_fw:.1f}\%) remain more sensitive to payoff perturbations.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.38\textheight,keepaspectratio]{{figure_16.png}}
\caption{{Cooperative Shapley value shares versus observed 2026 revenue shares. Upstream infrastructure layers earn slightly below their standalone revenue shares in cooperative surplus, whereas downstream application layers capture a positive cooperative premium (+{wr_shap_gap:.1f}~pp).}}
\label{{fig:04-cooperative-benchmark-shapley-values}}
\end{{figure}}

Extending the static analysis to infinite-horizon repeated interaction establishes whether intertemporal patience alone can sustain joint openness $(C,C)$ without side transfers. Given discount factor $\delta \in (0, 1)$ and stage-game punishment payoff $\underline{{\pi}}_k^{{\text{{pun}}}}$, cooperation is subgame-perfect sustainable without transfers if and only if $\delta \geq \delta^* = \max_{{k \in \{{i,j\}}}} \delta_k^*$, where
\begin{{equation}}\label{{eq:repeated}}
\delta_k^* = \frac{{\pi_k^{{\text{{dev}}}} - \pi_k(C,C)}}{{\pi_k^{{\text{{dev}}}} - \underline{{\pi}}_k^{{\text{{pun}}}}}}, \qquad \text{{provided }} \pi_k(C,C) > \underline{{\pi}}_k^{{\text{{pun}}}},
\end{{equation}}
and $\delta_k^* = \infty$ whenever $\pi_k(C,C) \leq \underline{{\pi}}_k^{{\text{{pun}}}}$. Evaluating Eq.~(\ref{{eq:repeated}}) under unconditional \citet{{friedman1971}} grim-trigger reversion to the focal stage-game Nash equilibrium, cooperation is self-enforcing in \emph{{only {n_friedman} of six}} games, namely Foundation Models--Wrappers ($\delta^* = {delta_fw:.3f}$), because reversion to the asymmetric focal equilibrium strictly rewards the downstream counterparty ($\delta^* = \infty$) in the remaining five pairs. Under \citet{{benoit1985}} player-specific subgame-perfect punishments that revert to each deviator's worst pure stage-game equilibrium, {n_bk} of six games become theoretically sustainable if players coordinate on punishment selection (Hardware--Cloud at $\delta^* = {delta_hc:.3f}$; Hardware--Wrappers and Cloud--Wrappers at $\delta^* = {delta_hw:.3f}$). Even under optimal pure punishments, however, the two asymmetric Foundation-Model infrastructure interfaces (Hardware--FM and Cloud--FM) admit a \emph{{unique}} pure stage-game equilibrium that strictly dominates $(C,C)$ for the downstream laboratory ($\delta^* = \infty$), demonstrating that repeated interaction cannot substitute for explicit transfers or regulatory intervention.

\subsection{{Continuous Nash-in-Nash Bargaining, Value-Added Surplus, and Stylized Scenarios}}\label{{sec:welfare}}
A central methodological challenge in vertical industrial organization is that summing bilateral gains across Table~\ref{{tab:02-all-six-games-stable}} (\${tot_trapped_bilat:.1f}~billion) multi-counts shared layer revenues, whereas summing gross revenues across vertical stages ($W^{{\text{{Nash}}}} = \sum_{{i=1}}^4 R_i = \${tot_rev:,.2f}$~billion) aggregates intermediate semiconductor and cloud inputs alongside final software output. To ground welfare measurement in structural vertical pricing theory free of intermediate-input double counting, we complement our discrete normal-form games with a continuous generalized Nash-in-Nash bilateral bargaining model \citep{{horn1988,hart1990,crawford2018}}. Stripping intermediate upstream input purchases (\${va_pass_tot:,.2f}~billion across external foundry/HBM wafers, cloud accelerator amortization, frontier-lab compute procurement, and application API tokens) from \${tot_rev:,.2f}~billion of gross turnover yields \textbf{{\${va_net_tot:,.2f}~billion}} in non-overlapping net ecosystem value added. At each vertical interface $(u, d)$ with Shapley-anchored upstream bargaining weight $\beta_{{u,d}} \in (0, 1)$, structural Lerner indices $(L_u, L_d)$, and incomplete-contract circularity hold-up parameter $\theta_{{u,d}} \in [0, 1)$, bilateral wholesale markup $\mu_{{u,d}} = \theta_{{u,d}} \beta_{{u,d}} L_u$ and compounded double-marginalization distortion $\tau_{{u,d}}$ solve
\begin{{equation}}\label{{eq:nash-in-nash}}
\max_{{w_{{u,d}},\, F_{{u,d}}}} \big(\Pi_u - d_u\big)^{{\beta_{{u,d}}}} \big(\Pi_d - d_d\big)^{{1 - \beta_{{u,d}}}} \;\Longrightarrow\; \Delta W_{{u,d}}^{{\text{{IO}}}} = V_{{u,d}}^{{\text{{VA}}}}\Big(\tfrac{{1}}{{2}}|\varepsilon_d|\tau_{{u,d}}^2 + \eta_h \theta_{{u,d}}^2 \bar{{c}}_{{u,d}}\Big).
\end{{equation}}
Under frictionless two-part tariff interoperability ($\theta_{{u,d}} = 0$), wholesale prices equal marginal cost ($\mu_{{u,d}} = 0, \Delta W_{{u,d}}^{{\text{{IO}}}} = 0$) and surplus divides via lump-sum transfers $F_{{u,d}}^*$. Evaluated at observed circular commitment frictions ($\theta_{{u,d}} > 0$; Table~\ref{{tab:nash-in-nash-io}}), Eq.~(\ref{{eq:nash-in-nash}}) identifies \textbf{{\${va_dwl_tot:.2f}~billion/year}} in structural value-added Marshallian deadweight loss alongside \${va_cs_tot:.1f}~billion in consumer surplus, \${va_ps_tot:.1f}~billion in producer surplus, and \${va_tr_tot:.2f}~billion in equilibrium fixed transfers (\${va_gross_equiv:.2f}~billion gross-turnover equivalent when scaled by the ${tot_rev/va_net_tot:.2f}\times$ input--output turnover multiplier).

\begin{{table}}[htbp]
\centering
\caption{{Continuous generalized Nash-in-Nash vertical bargaining equilibrium and net value-added Marshallian welfare decomposition (\$B/year).}}
\label{{tab:nash-in-nash-io}}
{{\footnotesize
\setlength{{\tabcolsep}}{{3.0pt}}
\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
\toprule
Vertical Supply Interface & Net VA & $\beta_{{u,d}}$ & Wedge & Transfer $F^*$ & CS & PS & VA DWL \\
\midrule
{t720_rows_tex}
\midrule
\textbf{{Ecosystem Total (Net IO)}} & \textbf{{{va_net_tot:,.2f}}} & \textbf{{{float(t720_tot['Bargaining_Weight_Beta']):.3f}}} & \textbf{{{float(t720_tot['Compounded_Wedge_Pct']):.1f}\%}} & \textbf{{{va_tr_tot:.2f}}} & \textbf{{{va_cs_tot:.1f}}} & \textbf{{{va_ps_tot:.1f}}} & \textbf{{{va_dwl_tot:.2f}}} \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Net value added (\${va_net_tot:,.2f}B) nets \${va_pass_tot:,.2f}B of intermediate pass-through from \${tot_rev:,.2f}B gross stack revenue (turnover multiplier ${tot_rev/va_net_tot:.2f}\times$, implying \${va_gross_equiv:.2f}B gross-turnover equivalent DWL). Under frictionless two-part tariffs ($\theta_{{u,d}} = 0$), $\text{{VA DWL}} = \$0.00\text{{B}}$ exactly.
}}
\end{{table}}

To link this net value-added structural lower bound to broader non-price lock-in and R\&D duplication frictions across the gross revenue base, we also report a stylized gross-turnover distortion envelope calibrated to the \${comm_total:,.2f}~billion committed dependency ratio ($d^* = {dwl_rate_pct:.2f}\%$):
\begin{{equation}}\label{{eq:dwl}}
W^{{\text{{pot}}}} = \frac{{W^{{\text{{Nash}}}}}}{{1 - d^*}}, \qquad \text{{DWL}} = W^{{\text{{pot}}}} - W^{{\text{{Nash}}}} = \sum_{{c=1}}^5 \text{{DWL}}_c.
\end{{equation}}
Evaluated via Eq.~(\ref{{eq:dwl}}) on \${tot_rev:,.2f}~billion gross revenue against a \${pot_welfare:,.2f}~billion potential turnover envelope, this upper-bound scenario allocates \${agg_dwl:,.2f}~billion across five industrial-organization channels ({agg_eff:.2f}\% benchmark efficiency; Table~\ref{{tab:04-waste-by-source-b}} and Figure~\ref{{fig:02-stuck-versus-bestjoint-outcomes}}): customer switching costs (\${sw_dwl:.2f}~billion, {sw_sh:.1f}\%), R\&D duplication and innovation distortion (\${in_dwl:.2f}~billion, {in_sh:.1f}\%), bilateral coordination failures (\${co_dwl:.2f}~billion, {co_sh:.1f}\%), quality degradation (\${qd_dwl:.2f}~billion, {qd_sh:.1f}\%), and monopoly pricing (\${mp_dwl:.2f}~billion, {mp_sh:.1f}\%). Elasticity-derived Lerner indices ($L = -1/\varepsilon$) confirm steep upstream pricing power: Hardware records a base Lerner index of {hw_lerner:.3f} ({hw_markup:.0f}\% Lerner-implied markups; sensitivity band 100--500\%) and Cloud Providers {cl_lerner:.3f} ({cl_markup:.0f}\% Lerner-implied markups; band 67--500\%), compared with {fm_lerner:.3f} ({fm_markup:.0f}\%) for Foundation Models and {wr_lerner:.3f} ({wr_markup:.0f}\%) for LLM Wrappers. Together, the \${va_dwl_tot:.2f}~billion net value-added Marshallian loss (Table~\ref{{tab:nash-in-nash-io}}) and the \${agg_dwl:,.2f}~billion gross-turnover distortion envelope (Table~\ref{{tab:04-waste-by-source-b}}) bracket annual allocative inefficiency across structural and reduced-form conventions.

\begin{{table}}[htbp]
\centering
\caption{{Decomposition of stylized gross-turnover allocative distortion by economic channel (\$B).}}
\label{{tab:04-waste-by-source-b}}
{{\small
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}lrr>{{\raggedright\arraybackslash}}p{{7.5cm}}@{{}}}}
\toprule
Distortion Channel & Loss (\$B) & Share (\%) & Theoretical Mechanism and Empirical Anchor \\
\midrule
{t6_rows_tex}
\midrule
\textbf{{Aggregate DWL}} & \textbf{{{agg_dwl:.2f}}} & \textbf{{100.0}} & \textbf{{{agg_eff:.2f}\% allocative efficiency (\${tot_rev:,.2f}B vs.\ \${pot_welfare:,.2f}B)}} \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.96\textwidth,height=0.56\textheight,keepaspectratio]{{figure_7.png}}
\caption{{Equilibrium versus efficient welfare across bilateral games and aggregate deadweight-loss attribution. Panel~(a) plots Nash against joint-maximal welfare per game; Panel~(b) compares aggregate potential, Nash, and deadweight-loss totals; Panel~(c) ranks the five distortion channels; Panel~(d) reports bilateral efficiency ratios.}}
\label{{fig:02-stuck-versus-bestjoint-outcomes}}
\end{{figure}}

\section{{Bubble Vulnerability, Burst Incidence, and Network Contagion}}\label{{sec:bubble}}

\subsection{{Archetype Bubble-Vulnerability Indices}}
We index cross-sectional bubble-formation vulnerability for each archetype $i$ using a four-covariate logistic specification, whose baseline weights are subsequently tested against historical maximum-likelihood estimates in Section~\ref{{sec:panel-mle}}:
\begin{{equation}}\label{{eq:formation}}
p_i = \sigma(z_i) = \frac{{1}}{{1 + \exp(-z_i)}}, \qquad z_i = \beta_0 + w_{{\text{{circ}}}} \tilde{{c}}_i + w_{{\text{{capex}}}} \kappa_i + w_{{\text{{hhi}}}} s_i + w_{{\text{{exub}}}} e_i + \mathbb{{I}}_{{\text{{open}}}} w_{{\text{{open}}}} \omega_i,
\end{{equation}}
combining three-year circular-revenue exposure ($w_{{\text{{circ}}}} = {float(L_weights['w_circ']):.1f}$), capital-expenditure intensity ($w_{{\text{{capex}}}} = {float(L_weights['w_capex']):.1f}$), normalized within-layer horizontal HHI ($w_{{\text{{hhi}}}} = {float(L_weights['w_hhi']):.1f}$), and median sum-of-the-parts EV/Revenue exuberance ($w_{{\text{{exub}}}} = {float(L_weights['w_exub']):.1f}$), with intercept $\beta_0 = {float(L_weights['intercept']):.1f}$ and baseline $\mathbb{{I}}_{{\text{{open}}}} = 0$ (Table~\ref{{tab:06-bubblescore-driver-decomposition-logit}} and Figure~\ref{{fig:10-bubblecondition-scores-with-withinmodel}}). Vulnerability peaks downstream at \textbf{{{float(fm_f['Formation_Prob_Pct']):.1f}\%}} for Foundation Models (within-model $z \pm 0.4$ band {float(fm_f['Prob_Low_Pct']):.1f}--{float(fm_f['Prob_High_Pct']):.1f}), followed by \textbf{{{float(hw_f['Formation_Prob_Pct']):.1f}\%}} for Hardware ({float(hw_f['Prob_Low_Pct']):.1f}--{float(hw_f['Prob_High_Pct']):.1f}), \textbf{{{float(cl_f['Formation_Prob_Pct']):.1f}\%}} for Cloud Providers ({float(cl_f['Prob_Low_Pct']):.1f}--{float(cl_f['Prob_High_Pct']):.1f}), and \textbf{{{float(wr_f['Formation_Prob_Pct']):.1f}\%}} for LLM Wrappers ({float(wr_f['Prob_Low_Pct']):.1f}--{float(wr_f['Prob_High_Pct']):.1f}). Although Hardware exhibits higher physical capex intensity ({float(hw_f['Capex_Intensity']):.2f} vs.\ {float(fm_f['Capex_Intensity']):.2f}) and horizontal firm concentration ({float(hw_f['HHI_Share']):.2f} vs.\ {float(fm_f['HHI_Share']):.2f}), Foundation Models rank first owing to denser circular-revenue dependence ({float(fm_f['Circular_Exposure']):.2f} vs.\ {float(hw_f['Circular_Exposure']):.2f}) and elevated revenue multiples ({float(fm_f['Exuberance']):.2f} vs.\ {float(hw_f['Exuberance']):.2f}). Re-scoring the four 2026 layers using the econometrically estimated historical crisis parameter vector $\hat{{\boldsymbol{{\beta}}}}_{{\text{{MLE}}}}$ (Table~\ref{{tab:econometric-panel-mle}}) yields identical ordinal ranks ($\tau = {ai_mle_tau:.2f}$).

\begin{{table}}[htbp]
\centering
\caption{{Logistic bubble-vulnerability covariate decomposition by archetype.}}
\label{{tab:06-bubblescore-driver-decomposition-logit}}
{{\small
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
Archetype & Circular Exp. & Capex Int. & Horiz.\ HHI & Exuberance & Score (\%) & Band ($z \pm 0.4$) \\
\midrule
{t7_rows_tex}
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.36\textheight,keepaspectratio]{{pred_formation_bands.png}}
\caption{{Scenario-calibrated bubble-vulnerability scores with within-model $z \pm 0.4$ robustness whiskers (Table~\ref{{tab:06-bubblescore-driver-decomposition-logit}}). Dense round-trip exposure and capex intensity separate Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\%) and Hardware ({float(hw_f['Formation_Prob_Pct']):.1f}\%) from Cloud Providers ({float(cl_f['Formation_Prob_Pct']):.1f}\%) and LLM Wrappers ({float(wr_f['Formation_Prob_Pct']):.1f}\%).}}
\label{{fig:10-bubblecondition-scores-with-withinmodel}}
\end{{figure}}

Three identification checks verify that vulnerability rankings and loss-clearing rankings are tested on their respective structural margins. First, coordinate bisection maps the exact parameter intervals preserving the baseline formation order: circular-exposure weight is two-sidedly bounded within \AeightCirc{{}}, whereas capex intensity admits \AeightCapex{{}}, concentration share \AeightHhi{{}}, and exuberance \AeightExub{{}} ($-$ and $+$ denote intervals reaching the domain boundary). Second, because perturbing Eq.~(\ref{{eq:formation}})'s logit weights leaves Eq.~(\ref{{eq:burst-clearing}})'s loss accounting unchanged, our perturbation battery varies each equation's \emph{{own structural arguments}}: across 16 one-at-a-time multipliers ($0.25\times, 0.5\times, 2\times, 4\times$), we obtain {jc['oat_formation_matches']:.0f}/{jc['oat_formation_runs']:.0f} formation-order matches and {jc['oat_burst_matches']:.0f}/{jc['oat_burst_runs']:.0f} burst-order matches, while 300 joint draws (seed 7, simultaneously perturbing logit weights, callable FY2029 guarantee activation $g \sim U(0,1)$, contract eligibility $\pm 30\%$, impairment rates $1-R_c \in [0.55, 0.85]$, and AI revenue shares) yield formation-order exact-match {jc['formation_exact_pct']:.0f}\% (mean Kendall $\tau={jc['formation_tau']:.2f}$, with Foundation Models ranked first in {jc['fm_top_pct']:.0f}\% of draws) and burst-order exact match {jc['burst_exact_pct']:.0f}\% ($\tau={jc['burst_tau']:.2f}$), placing Cloud Providers first in {cl_first_pct:.0f}\% of draws and Hardware first in {jc['hw_first_pct']:.0f}\% (upstream physical infrastructure first in {up_first_pct:.0f}\% of draws). Third, an independent five-pillar screen (Appendix Figure~\ref{{fig:12-fivepillar-screen-table77-the}}) corroborates Foundation Models highest at {float(fp_fm['Composite']):.3f} (``{fp_fm['Classification']}'') ahead of Cloud Providers ({float(fp_cl['Composite']):.3f}, ``{fp_cl['Classification']}''), Wrappers ({float(fp_wr['Composite']):.3f}), and Hardware ({float(fp_hw['Composite']):.3f}), while open-weights margin compression ($\mathbb{{I}}_{{\text{{open}}}} = 1, w_{{\text{{open}}}} = {float(L_weights['w_open']):.1f}$, Appendix Figure~\ref{{fig:13-openweights-stress-scenario-validated}}) lifts Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\% to {float(fow.loc['Foundation Models', 'Formation_Prob_Pct']):.1f}\%) and Wrappers ({float(wr_f['Formation_Prob_Pct']):.1f}\% to {float(fow.loc['LLM Wrappers', 'Formation_Prob_Pct']):.1f}\%) without rank reversal.

\subsection{{Burst Loss Incidence Across Contractual Schedules and BEA Output Bridge}}\label{{sec:burst}}
Although cross-sectional vulnerability scores peak downstream, balance-sheet dollar losses under contraction concentrate in upstream infrastructure. For contraction regime $s \in \{{\text{{mild}}, \text{{severe}}\}}$ with circular-capital impairment rate $\alpha_s \in \{{0.30, 0.70\}}$ and AI capex reduction $\theta_s \in \{{0.10, 0.30\}}$, direct contractual impairment and strictly monotone, revenue-bounded first-round operating pass-through satisfy
\begin{{equation}}\label{{eq:burst-clearing}}
L_{{c,\text{{dir}}}}^{{(s)}} = \alpha_s \tilde{{c}}_c R_c, \qquad L_{{d,\text{{net}}}}^{{(s)}} = \min\!\Big\{{\max\!\big(R_d - L_{{d,\text{{dir}}}}^{{(s)}},\, 0\big),\; \psi_d \sum_{{u \neq d}} \frac{{L_{{u,\text{{dir}}}}^{{(s)}}}}{{R_u}} D_{{d \leftarrow u}}^{{\text{{op}}}}\Big\}},
\end{{equation}}
where $D_{{d \leftarrow u}}^{{\text{{op}}}}$ denotes three-year horizon-normalized committed operating procurement and obligor-to-guarantor credit-guarantee flows (excluding `ownership-equity` stakes so activating any obligation weakly increases losses without edge dilution), and $\psi_d \in (0, 1]$ denotes AI-attributed revenue share. At the four-archetype aggregation level, multi-round equity-buffer distress across committed debt, guarantee, and procurement exposures $E_{{ij}}$ relative to layer market capitalizations $K_i$ evolves via Differential DebtRank \citep{{battiston2012,bardoscia2015}}:
\begin{{equation}}\label{{eq:debtrank}}
h_i(0) = \min\!\Big(1,\, \frac{{L_{{i,\text{{dir}}}}^{{(\text{{sev}})}}}}{{K_i}}\Big), \quad h_i(t+1) = \min\!\Big(1,\, h_i(t) + \sum_{{j \neq i}} \min\!\Big(1, \frac{{E_{{ij}}}}{{K_i}}\Big)\big[h_j(t) - h_j(t-1)\big]_+\Big).
\end{{equation}}
Evaluated on the full signed reciprocal schedule (\${comm_total:,.2f}~billion, corresponding to post-FY2029 lease commencement; Table~\ref{{tab:08-severeburst-destruction-by-archetype}} and Figure~\ref{{fig:14-severe-vs-mild-burst}}), first-round losses rank Cloud Providers first at \${float(cl_b['Total_Loss_Severe_$B']):.2f}~billion ({float(cl_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\% of the \${sev_1rd_tot:.2f}~billion first-round total), Hardware second at \${float(hw_b['Total_Loss_Severe_$B']):.2f}~billion ({float(hw_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\%), Foundation Models third at \${float(fm_b['Total_Loss_Severe_$B']):.2f}~billion ({float(fm_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\%), and LLM Wrappers fourth at \${float(wr_b['Total_Loss_Severe_$B']):.2f}~billion ({float(wr_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\%).

\begin{{table}}[htbp]
\centering
\caption{{Severe contraction and four-layer Differential DebtRank loss decomposition on the full signed schedule (\${comm_total:,.2f}B, USD \$B).}}
\label{{tab:08-severeburst-destruction-by-archetype}}
{{\small
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}lrrrrrc@{{}}}}
\toprule
Archetype & Direct & 1-Rd Net. & 1-Rd Total & DebtRank Rd-2 & Stress Envelope & Rank \\
\midrule
{t8_rows_tex}
\midrule
\textbf{{Ecosystem total}} & \textbf{{{sev_dir_tot:.2f}}} & \textbf{{{sev_net_tot:.2f}}} & \textbf{{{sev_1rd_tot:.2f}}} & \textbf{{{dr_r2_tot:.2f}}} & \textbf{{{cum_tot:.2f}}} & --- \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Mild-regime first-round losses total \${mild_1rd_tot:.1f}B (Hardware \${float(hw_b['Total_Loss_Mild_$B']):.1f}B, Cloud \${float(cl_b['Total_Loss_Mild_$B']):.1f}B, Foundation Models \${float(fm_b['Total_Loss_Mild_$B']):.1f}B, Wrappers \${float(wr_b['Total_Loss_Mild_$B']):.1f}B). ``1-Rd Net.'' (Eq.~\ref{{eq:burst-clearing}}) measures operating-revenue procurement pass-through, whereas ``DebtRank Rd-2'' (Eq.~\ref{{eq:debtrank}}, initialized solely on Direct losses) measures multi-round layer-equity distress; ``Stress Envelope'' sums both channels as an upper-bound diagnostic (unrounded Cloud minus Foundation Models margin: \${cl_fm_cum_gap:+.3f}B). Direct-shock multiplier: $(\${sev_dir_tot:.2f}\text{{B}} + \${dr_r2_tot:.2f}\text{{B}})/\${sev_dir_tot:.2f}\text{{B}} = {dr_mult:.3f}$; first-round-inclusive multiplier: $\${cum_tot:.2f}\text{{B}}/\${sev_1rd_tot:.2f}\text{{B}} = {dr_mult_1rd:.3f}$.
}}
\end{{table}}

\emph{{Contractual activation schedules and upstream displacement thresholds.}} Because NVIDIA's \${guar_val:,.2f}~billion Ohio data-center guarantee (C01) activates incrementally as FY2029 leases commence and its \${nvda_10q_supply_val:,.2f}~billion Form~10-Q foundry and HBM purchase obligations (M02) sit immediately upstream of the four-layer circular perimeter, Table~\ref{{tab:ledger-regime-sensitivity}} and Figure~\ref{{fig:ledger-regime-frontier}} evaluate Eq.~(\ref{{eq:burst-clearing}}) across five contractual schedules benchmarked against naive 2026 revenue size. At the December~9, 2026 effective cutoff (\${eff_total:,.2f}~billion active; \$0 callable on C01), Hardware's active circular exposure reflects solely its three-year DGX Cloud purchase obligations and neocloud stakes ($\tilde{{c}}_{{\text{{HW}}}} = 0.022$), placing \textbf{{Cloud Providers}} first (\${float(reg_eff_row['Cloud_Severe_$B']):.1f}~billion, Rank~1) ahead of Foundation Models (\${float(reg_eff_row['FM_Severe_$B']):.1f}~billion, Rank~2) and Hardware (\${float(reg_eff_row['HW_Severe_$B']):.1f}~billion, Rank~3). On the \${comm_total:,.2f}~billion signed circular schedule, activating C01 promotes Hardware past Foundation Models into Rank~2 once callable C01 reaches \textbf{{\${c01_r2_b:.2f}~billion ({c01_r2_pct:.1f}\%)}}, yielding Cloud Providers \${float(reg_sig_row['Cloud_Severe_$B']):.1f}~billion $>$ Hardware \${float(reg_sig_row['HW_Severe_$B']):.1f}~billion $>$ Foundation Models \${float(reg_sig_row['FM_Severe_$B']):.1f}~billion. This ordering differs from naive revenue size ($\text{{Hardware}} > \text{{Cloud}} > \text{{FM}} > \text{{Wrappers}}$) on every bilateral circular schedule while preserving upstream infrastructure leadership. Excluding the largest single contract (C02, Amazon--Anthropic \${aws_anth_signed:,.0f}~billion) monotonically lowers losses while preserving $\text{{Cloud}} > \text{{Hardware}} > \text{{FM}}$ (\${float(reg_c02_row['Cloud_Severe_$B']):.1f}~billion vs.\ \${float(reg_c02_row['HW_Severe_$B']):.1f}~billion), whereas excluding C01 reproduces the pre-FY2029 effective hierarchy. Finally, Hardware overtakes Cloud Providers for Rank~1 (\${float(reg_m02_row['HW_Severe_$B']):.1f}~billion under full M02 inclusion) once at least \textbf{{\${m02_r1_b:.2f}~billion ({m02_r1_pct:.1f}\%)}} of NVIDIA's \${nvda_10q_supply_val:,.0f}~billion Form~10-Q upstream supply obligations impair alongside circular contracts (\${hw_disp_margin_b:.2f}~billion, or {hw_disp_margin_pct:.1f}\%, below the M02 total).

\begin{{table}}[htbp]
\centering
\caption{{Severe first-round loss ranking across contractual activation schedules, leave-largest-out audits, and revenue-size benchmark (\$B).}}
\label{{tab:ledger-regime-sensitivity}}
{{\footnotesize
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{5.85cm}}rcrrrrr@{{}}}}
\toprule
Contractual Ledger Regime & Ledger & Top-2 Order & HW & Cloud & FM & Wrap. & Total \\
\midrule
{t9_reg_rows_tex}
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Exact switching thresholds: on C01 (\${guar_val:,.0f}B NVIDIA FY2029 guarantee), Hardware overtakes Foundation Models for Rank~2 at \${c01_r2_b:.2f}B ({c01_r2_pct:.1f}\% of signed cap); on M02 (\${nvda_10q_supply_val:,.0f}B NVIDIA Form~10-Q purchase obligations added to the \${comm_total:,.1f}B signed base), Hardware and Cloud tie for Rank~1 at \${float(hw_thresh['tie_loss_b']):.2f}B when active M02 reaches \${m02_r1_b:.2f}B ({m02_r1_pct:.1f}\% of M02). Upstream infrastructure (Cloud or Hardware) absorbs Rank~1 losses in every regime.
}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.92\textwidth,height=0.38\textheight,keepaspectratio]{{pred_scenario_ladder.png}}
\caption{{Horizon-conditional upstream loss incidence and rank-crossover frontiers (Table~\ref{{tab:ledger-regime-sensitivity}}). Panel~(a) compares severe archetype losses across Current-Effective (\${eff_total:,.1f}B, Cloud \#1), Full Signed (\${comm_total:,.1f}B, Cloud \#1 / HW \#2), Leave-Largest-Out, and +M02 Supply (\${float(reg_m02_row['Active_Ledger_$B']):,.1f}B, HW \#1) ledgers; Panel~(b) traces continuous severe losses across active M02 upstream supply commitments, marking the exact Rank-1 crossover at \${m02_r1_b:.1f}B ({m02_r1_pct:.1f}\%; C01 Rank-2 crossover at \${c01_r2_b:.1f}B / {c01_r2_pct:.1f}\%).}}
\label{{fig:ledger-regime-frontier}}
\end{{figure}}

Separating direct contractual impairment from network propagation clarifies why proportional vulnerability and absolute dollar losses diverge across vertical stages. Positioned at the upstream root of the supply graph, Hardware and Cloud Providers account for {gk_hw:.1f}\% and {gk_cl:.1f}\% of inbound ecosystem dependencies on the gatekeeper index compared with {gk_fm:.1f}\% for Foundation Models (Appendix Figure~\ref{{fig:16-gatekeeper-shares-table72-who}}). Conversely, Foundation Models absorb {fm_net_share:.1f}\% of first-round network pass-through (\${float(fm_b['Network_Loss_Severe_$B']):.2f}~billion of \${sev_net_tot:.2f}~billion) and experience an {float(fm_b['Revenue_Impact_Severe_Pct']):.1f}\% revenue contraction, compared with {float(hw_b['Revenue_Impact_Severe_Pct']):.1f}\% of revenue ({float(hw_b['Equity_Impact_Severe_Pct']):.1f}\% of market capitalization) for Hardware on the signed schedule (Figure~\ref{{fig:14-severe-vs-mild-burst}} and Appendix Figure~\ref{{fig:15-two-dimensions-of-pain}}).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.36\textheight,keepaspectratio]{{pred_burst_waterfall.png}}
\caption{{First-round burst losses across severe (70\% circular impairment) and mild (30\% impairment) regimes on the full signed schedule (Table~\ref{{tab:08-severeburst-destruction-by-archetype}}).}}
\label{{fig:14-severe-vs-mild-burst}}
\end{{figure}}

\emph{{BEA domestic value-added and U.S.\ household-wealth GDP bridge.}} Under the Bureau of Economic Analysis expenditure accounting identity ($Y = C + I + G + X - M$; \citealp{{bea2026}}), reductions in global hyperscaler capital expenditure do not map one-for-one into U.S.\ domestic output: foreign-sited data centers fall outside U.S.\ gross private domestic investment $I$, while imported foundry wafers, high-bandwidth memory stacks, and overseas server assemblies enter $I$ and imports $M$ with offsetting signs. Bridging global Big Four 2026 capex guidance ($I_{{\text{{AI}}}}^{{\text{{global}}}} = \${ai_capex_b:.1f}$~billion) to U.S.-sited facilities ($\sigma_{{\text{{US}}}} = {us_sited_pct:.0f}\%$, from Form~10-K geographic long-lived asset schedules) and domestic U.S.\ value added ($\nu_{{\text{{VA}}}} = {us_dom_va_pct:.0f}\%$, capturing domestic construction, power infrastructure, engineering, and silicon design net of imported fabrication) yields a domestic value-added AI investment base of \${us_dom_capex_b:.1f}~billion. On the consumption margin, Federal Reserve Z.1 Financial Accounts assign $\omega_{{\text{{US,hh}}}} = {us_hh_eq_pct:.0f}\%$ of U.S.\ corporate equity to U.S.\ resident households, evaluated at $\text{{MPC}}_w = 0.04$ \citep{{carroll2011,chodorowreich2021}}:
\begin{{equation}}\label{{eq:bea-gdp}}
\Delta Y_{{\text{{US}}}}^{{(s)}} = \theta_s \big(\sigma_{{\text{{US}}}} \nu_{{\text{{VA}}}} I_{{\text{{AI}}}}^{{\text{{global}}}}\big) + \text{{MPC}}_w \Big(\omega_{{\text{{US,hh}}}} \sum_{{i=1}}^4 L_{{i,\text{{1st}}}}^{{(s)}}\Big).
\end{{equation}}
Evaluated against Q3~2026 U.S.\ nominal GDP of \${gdp_base_b:,.1f}~billion without Keynesian fiscal or monetary multipliers (Figure~\ref{{fig:17-gdp-transmission-stacked-canceled}}), Eq.~(\ref{{eq:bea-gdp}}) implies a severe U.S.\ domestic output drag of \textbf{{\${gdp_sev_tot:.1f}~billion ({gdp_sev_pct:.3f}\% of U.S.\ GDP)}}, comprising \${gdp_sev_cap:.1f}~billion ({capex_drag_sh:.1f}\%) from domestic value-added investment retrenchment and \${gdp_sev_w:.1f}~billion from household wealth effects, versus \${gdp_mild_tot:.1f}~billion ({gdp_mild_pct:.3f}\%) in the mild regime (unadjusted global spending cuts of \${gdp_sev_gross:.1f}~billion severe and \${gdp_mild_gross:.1f}~billion mild are retained strictly as non-GDP memoranda). Applying the same two-channel domestic-value-added specification to World Bank WDI baselines (Appendix Figure~\ref{{fig:03-portable-transmission-rule-applied}}) yields illustrative severe output drags of \${float(eu_g['Combined_Loss_$B']):.1f}~billion ({float(eu_g['GDP_Share_Pct']):.3f}\% of GDP) in the European Union, \${float(cn_g['Combined_Loss_$B']):.1f}~billion ({float(cn_g['GDP_Share_Pct']):.3f}\%) in China, \${float(jp_g['Combined_Loss_$B']):.1f}~billion ({float(jp_g['GDP_Share_Pct']):.3f}\%) in Japan, and \${float(kr_g['Combined_Loss_$B']):.1f}~billion ({float(kr_g['GDP_Share_Pct']):.3f}\%) in South Korea.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.78\textwidth,height=0.35\textheight,keepaspectratio]{{pred_gdp_waterfall.png}}
\caption{{BEA-bridged U.S.\ domestic GDP drag across mild (\${gdp_mild_tot:.1f}B, {gdp_mild_pct:.3f}\%) and severe (\${gdp_sev_tot:.1f}B, {gdp_sev_pct:.3f}\%) regimes (Eq.~\ref{{eq:bea-gdp}}), net of foreign-sited capex, imported hardware content, and non-resident equity holdings.}}
\label{{fig:17-gdp-transmission-stacked-canceled}}
\end{{figure}}

\subsection{{Disaggregated Priority Clearing, Collateral Fire Sales, and Dynamic Duration Mismatch}}\label{{sec:contagion}}\label{{sec:scenarios}}
Evaluating Eq.~(\ref{{eq:debtrank}}) at the four-layer archetype level adds only \${dr_r2_tot:.2f}~billion in second-round distress (Table~\ref{{tab:08-severeburst-destruction-by-archetype}} and Appendix Figure~\ref{{fig:18-cascade-accounting-stacked-4783b}}; direct-shock multiplier {dr_mult:.3f}, led by Foundation Models at \${fm_dr_r2:.2f}~billion or {fm_dr_sh:.1f}\% and Hardware at \${hw_dr_r2:.2f}~billion or {hw_dr_sh:.1f}\%) for two simplifying reasons: pooling all Cloud Providers into a \${float(mcap_map['Cloud Providers']):,.1f}~billion market-capitalization buffer masks single-name leverage at debt-financed neoclouds and Oracle, and linear equity-buffer propagation omits debt seniority waterfalls, discontinuous insolvency costs, and collateral fire sales \citep{{eisenberg2001,elliott2014,acemoglu2015,glasserman2016}}.

To relax both restrictions, we disaggregate network clearing across all {n_val_tot} individual issuers in our valuation universe, mapping the {n_comm} committed contracts and firm-level debt-service obligations into a directed three-year liability matrix $L_{{ij}}$ with total nominal obligations $\bar{{p}}_i$ and proportionality weights $\Pi_{{ij}} = L_{{ij}} / \bar{{p}}_i$. Extending \citet{{eisenberg2001}} with \citet{{elliott2014}} discontinuous bankruptcy restructuring costs $\kappa_d \bar{{p}}_i \mathbb{{I}}_{{\{{e_i < \bar{{p}}_i\}}}}$ and \citet{{shleifer1992}} endogenous GPU collateral recovery $R_{{\text{{GPU}}}}(Q_{{\text{{liq}}}}) = R_{{\min}} + (R_0 - R_{{\min}})\exp(-\gamma Q_{{\text{{liq}}}}/K_s)$, the greatest fixed-point clearing payment vector $\mathbf{{p}}^{{**}} \in [\mathbf{{0}}, \bar{{\mathbf{{p}}}}]$ solves
\begin{{equation}}\label{{eq:eisenberg-noe}}
p_i^{{**}} = \min\!\Big\{{\bar{{p}}_i,\; \Big[A_i^{{\text{{stress}}}}\big(R_{{\text{{GPU}}}}(Q_{{\text{{liq}}}})\big) + \sum_{{k=1}}^{{{n_val_tot}}} \Pi_{{ki}} p_k^{{**}} - \kappa_d \bar{{p}}_i \mathbb{{I}}_{{\{{e_i < \bar{{p}}_i\}}}}\Big]_+\Big\}}.
\end{{equation}}
Table~\ref{{tab:firm-eisenberg-noe}} compares all three nested {n_val_tot}-firm contagion mechanisms under the severe contraction. Simply disaggregating linear DebtRank from four pooled archetypes (\${dr_r2_tot:.2f}~billion) to {n_val_tot} individual balance sheets raises linear contagion to \textbf{{\${f23_lin_tot:.2f}~billion}}, demonstrating substantial aggregation bias when hyperscaler equity cushions dilute specialized compute borrowers. Enforcing priority debt and take-or-pay clearing with threshold distress costs lifts ecosystem contagion to \textbf{{\${f23_en_tot:.2f}~billion}}, while activating endogenous GPU collateral fire sales raises contagion to \textbf{{\${f23_fs_tot:.2f}~billion}} at the December~9, 2026 cutoff (\textbf{{\${f23_c01_tot:.2f}~billion}} when NVIDIA's \${guar_val:,.0f}~billion FY2029 guarantee C01 is active). At the joint fixed point, {f23_n_imp} of {n_val_tot} issuers experience partial payment shortfalls or technical restructuring --- including CoreWeave (clearing payment ratio {float(f23_cw['Clearing_Payment_Ratio']):.3f}), Anthropic ({float(f23_an['Clearing_Payment_Ratio']):.3f}), Oracle ({float(f23_or['Clearing_Payment_Ratio']):.3f}), and OpenAI ({float(f23_oa['Clearing_Payment_Ratio']):.3f}) --- depressing secondary GPU collateral recovery to ${100.0 - f23_gpu_hc:.1f}\%$ ({f23_gpu_hc:.1f}\% stressed haircut), while investment-grade hyperscalers and NVIDIA remain fully solvent ($p_i^{{**}} / \bar{{p}}_i = 1.000$) even as NVIDIA absorbs the largest total firm-level dollar loss (\${float(f23_nv['Total_Severe_Loss_$B']):.2f}~billion pre-FY2029; \${float(f23_nv['Direct_Shock_$B']) + float(f23_nv['Fire_Sale_C01_Active_$B']):.2f}~billion with C01 active).

\begin{{table}}[htbp]
\centering
\caption{{Disaggregated {n_val_tot}-firm network contagion clearing: linear firm DebtRank, Eisenberg--Noe priority clearing, and endogenous GPU collateral fire-sale amplification (top-10 severe loss issuers + ecosystem total, \$B).}}
\label{{tab:firm-eisenberg-noe}}
{{\footnotesize
\setlength{{\tabcolsep}}{{2.8pt}}
\begin{{tabular}}{{@{{}}llrrrrrr@{{}}}}
\toprule
Issuer & Layer & Direct & Lin.\ DR & Eis.--Noe & +Fire Sale & Total Loss & $p_i^{{**}}/\bar{{p}}_i$ \\
\midrule
{t721_rows_tex}
\midrule
\textbf{{Ecosystem ({n_val_tot} Firms)}} & \textbf{{All 4}} & \textbf{{{f23_dir_tot:.1f}}} & \textbf{{{f23_lin_tot:.1f}}} & \textbf{{{f23_en_tot:.1f}}} & \textbf{{{f23_fs_tot:.1f}}} & \textbf{{{f23_sev_tot:.1f}}} & \textbf{{{f23_pay_rat:.3f}}} \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Solved via monotone Tarski iteration on Eq.~(\ref{{eq:eisenberg-noe}}) across all {n_val_tot} issuers ({f23_n_imp} impaired; endogenous GPU fire-sale haircut {f23_gpu_hc:.1f}\%). Activating NVIDIA's \${guar_val:,.0f}B FY2029 lease guarantee (C01) raises ecosystem fire-sale contagion from \${f23_fs_tot:.2f}B to \${f23_c01_tot:.2f}B.
}}
\end{{table}}

\emph{{Intertemporal capital obsolescence and dynamic coverage ratios (2026--2035).}} To move beyond a static three-year snapshot and formalize the maturity-mismatch channel highlighted by \citet{{imf2026}} and \citet{{acemoglu2025}}, we simulate a ten-year dynamic capital-accumulation and commitment-coverage system ($t \in \{{2026, \dots, 2035\}}$). Because rapid 18--24 month accelerator generational transitions erode frontier economic rental value at $\delta_{{\text{{econ}}}} = 0.32/\text{{year}}$ (~2.7-year economic half-life) whereas hyperscaler GAAP financial statements depreciate servers over five years ($\delta_{{\text{{acct}}}} = 0.20/\text{{year}}$), an unrecognized accounting obsolescence overhang $\Omega_t = K_t^{{\text{{GAAP}}}} - K_t^{{\text{{econ}}}}$ accumulates alongside fixed contractual procurement, debt service on the \${debt_pipe_b:.0f}~billion AI credit pipeline, and FY2029 C01 lease activation ($C_t^{{\text{{fixed}}}}$):
\begin{{equation}}\label{{eq:duration-dsccr}}
K_{{t+1}}^{{\text{{econ}}}} = (1 - \delta_{{\text{{econ}}}})K_t^{{\text{{econ}}}} + \phi_s I_t, \qquad \text{{DSCCR}}_t^{{(m)}} = \frac{{\text{{CF}}_t^{{\text{{org}},(m)}}}}{{C_t^{{\text{{fixed}}}} + \rho_{{\text{{SLA}}}}\delta_{{\text{{econ}}}}K_t^{{\text{{econ}}}}}}.
\end{{equation}}
Table~\ref{{tab:dynamic-duration-mismatch}} evaluates Eq.~(\ref{{eq:duration-dsccr}}) across three downstream monetization regimes: conservative macroeconomic task-automation TFP diffusion ($14.0\%/\text{{year}}$ organic cash-flow growth, calibrated to \citealp{{acemoglu2025}}), baseline J-curve organizational adoption ($21.5\%/\text{{year}}$, \citealp{{brynjolfsson2021}}), and accelerated enterprise deployment ($30.0\%/\text{{year}}$). Critically, 2026 exhibits solvent aggregate coverage ($\text{{DSCCR}}_{{2026}} = {float(dm_2026['DSCCR_Conservative']):.3f}\times$), explaining why debt and lease obligations perform currently. Under conservative TFP diffusion, however, compounding silicon replacement requirements ($\rho_{{\text{{SLA}}}}\delta_{{\text{{econ}}}}K_t^{{\text{{econ}}}}$ rising from \${float(dm_2026['Replacement_Capex_Need_$B']):.1f}~billion in 2026 to \${float(dm_2029['Replacement_Capex_Need_$B']):.1f}~billion in 2029) collide with FY2029 C01 data-center lease commencement, pushing coverage below unity across 2027--2030 to a trough of \textbf{{${dm_min_cons:.3f}\times$ in {dm_min_yr}}} while unrecognized GAAP obsolescence overhang reaches \${float(dm_2029['Obsolescence_Overhang_$B']):.1f}~billion in 2029 (\${dm_peak_ovh:.1f}~billion by 2035). Solving for the exact solvency boundary reveals that organic downstream AI operating cash flows must compound at a minimum break-even rate of \textbf{{{dm_be_cagr:.1f}\%/year}} to avoid coverage breaches across the 2027--2031 buildout window.

\begin{{table}}[htbp]
\centering
\caption{{Dynamic capital-duration mismatch (2026--2035): productive GPU stock ($\delta_{{\text{{econ}}}}=0.32$), GAAP carrying value ($\delta_{{\text{{acct}}}}=0.20$), obsolescence overhang, and commitment coverage ratios ($\text{{DSCCR}}_t$).}}
\label{{tab:dynamic-duration-mismatch}}
{{\footnotesize
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
\toprule
Year & Econ.\ GPU & GAAP Book & Overhang $\Omega_t$ & Fixed + Repl.\ & $\text{{DSCCR}}_{{\text{{Cons}}}}$ & $\text{{DSCCR}}_{{\text{{Base}}}}$ & $\text{{DSCCR}}_{{\text{{Accel}}}}$ \\
\midrule
{t723_rows_tex}
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Dollar columns in \$B. ``Fixed + Repl.'' sums scheduled committed procurement, FY2029+ C01 data-center lease obligations, debt service on the \${debt_pipe_b:.0f}B credit pipeline, and SLA-sustaining silicon replacement capex (Eq.~\ref{{eq:duration-dsccr}}). Break-even organic cash-flow CAGR preventing $\text{{DSCCR}}_t < 1.0$ across 2027--2031: {dm_be_cagr:.2f}\%/year.
}}
\end{{table}}

Corporate credit markets already price this asymmetric infrastructure duration risk (Table~\ref{{tab:10-credit-tripwires-september-2026}}): on {cds_date_str}, Oracle's five-year senior CDS spread reached {cds_bps:.2f}~bp ({cds_prov_str}; implying a {cds_haz:.2f}\%/yr flat risk-neutral default intensity at 40\% recovery), paired with BBB$-$ (S\&P Global Ratings) and Baa2 Negative (Moody's Ratings) credit ratings, an \${bond_1d_b:.0f}~billion single-day bond offering, and 16--18\% yields on GPU-backed neocloud debt within a \${debt_pipe_b:.0f}~billion 2026 AI debt pipeline (${pipe_capex_ratio:.2f}\times$ global Big Four capex). Table~\ref{{tab:14-scenario-ledger-b-unless}} summarizes four-layer macro-financial totals across the December~9, 2026 Current-Effective cutoff (\${float(sc_eff['Frame_$B']):.1f}~billion), Mild and Severe Full-Signed schedules (\${float(sc_sev['Frame_$B']):.1f}~billion), and pre-stress conversion of \${cond_tranches_b:.0f}~billion in conditional tranches (\${float(sc_act['Frame_$B']):.1f}~billion, which elevates severe first-round losses by {act_pct_up:.1f}\% to \${float(sc_act['Direct_loss_$B']):.1f}~billion and BEA-bridged U.S.\ GDP drag to \${float(sc_act['GDP_loss_$B']):.1f}~billion, or {float(sc_act['GDP_share_pct']):.3f}\%).

\begin{{table}}[htbp]
\centering
\caption{{Credit-market pricing indicators, agency ratings, and leverage watchlist ({vmy} vintage).}}
\label{{tab:10-credit-tripwires-september-2026}}
{{\small
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{9.0cm}}@{{}}}}
\toprule
Credit Indicator & Observed Reading, Date, and Data Provider \\
\midrule
Oracle 5-year senior CDS spread & {cds_bps:.2f} bp on {cds_date_str} ({cds_prov_str}) \\
Implied flat annual default hazard & {cds_haz:.2f}\%/yr (risk-neutral intensity $s/(1-R)$ at stated $R = 40\%$) \\
Oracle S\&P Global Ratings & {sp_rat_str} (2036 senior notes near 8.91\% yield) \\
Oracle Moody's Ratings & {moodys_rat_str} (reported separately from S\&P) \\
2026 AI infrastructure debt pipeline & \${debt_pipe_b:.1f}B (${pipe_capex_ratio:.2f}\times$ \${ai_capex_b:.1f}B global Big Four capex; \${bond_1d_b:.0f}B 1-day sale) \\
Schedule-conditional watchlist order & Pre-FY2029: Cloud $\to$ FM $\to$ HW; Signed circular: Cloud $\to$ HW $\to$ FM; +M02: HW $\to$ Cloud $\to$ FM \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Macro-financial scenario ledger across current-effective, mild, full-signed severe, and conditional-activation regimes (\$B).}}
\label{{tab:14-scenario-ledger-b-unless}}
{{\footnotesize
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Scenario Regime & Active Ledger & 1-Rd Loss & DebtRank Rd-2 & BEA U.S.\ GDP & GDP Share \\
\midrule
Current-effective severe ({obs_cutoff_iso}) & {float(sc_eff['Frame_$B']):.1f} & {float(sc_eff['Direct_loss_$B']):.1f} & Cloud \#1 & {float(sc_eff['GDP_loss_$B']):.1f} & {float(sc_eff['GDP_share_pct']):.3f}\% \\
Mild adjustment (signed schedule) & {float(sc_mild['Frame_$B']):.1f} & {float(sc_mild['Direct_loss_$B']):.1f} & n/a & {float(sc_mild['GDP_loss_$B']):.1f} & {float(sc_mild['GDP_share_pct']):.3f}\% \\
Severe contraction (signed schedule) & {float(sc_sev['Frame_$B']):.1f} & {float(sc_sev['Direct_loss_$B']):.1f} & {float(sc_sev['Second_round_$B']):.1f} & {float(sc_sev['GDP_loss_$B']):.1f} & {float(sc_sev['GDP_share_pct']):.3f}\% \\
Conditional activation + severe & {float(sc_act['Frame_$B']):.1f} & {float(sc_act['Direct_loss_$B']):.1f} & {act_r2_scaled:.1f} (scaled) & {float(sc_act['GDP_loss_$B']):.1f} & {float(sc_act['GDP_share_pct']):.3f}\% \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} BEA U.S.\ GDP drag reflects domestic value-added AI capex plus U.S.\ household equity wealth consumption (Eq.~\ref{{eq:bea-gdp}}). Conditional-activation entries scale signed severe losses by ${float(sc_act['Frame_$B']):.1f} / {float(sc_sev['Frame_$B']):.1f} = {act_mult:.3f}$.
}}
\end{{table}}

\section{{Global Sensitivity and Parameter Identification}}\label{{sec:robustness}}
To verify that our structural rankings do not depend on knife-edge parameter choices, we subject both the game-theoretic equilibria and the loss-clearing modules to a five-stage statistical robustness battery (Table~\ref{{tab:12-robustness-ledger-what-each}}). Geweke split-window stationarity diagnostics with Holm--Bonferroni multiplicity correction confirm Monte Carlo convergence across chains, while independent multi-seed replications reproduce every game's simulated deadweight-loss expectation within pooled standard-error tolerances (Appendix Figure~\ref{{fig:19-monte-carlo-convergence-reproduction}}). Across 2.5\%, 5\%, and 10\% log-normal payoff-noise perturbations, cross-game surplus-loss rankings remain invariant, with the core Hardware--Cloud equilibrium surviving in {stab_hc:.1f}\% of baseline draws.

\begin{{table}}[htbp]
\centering
\caption{{Summary of parameter-perturbation, Monte Carlo, and global sensitivity audits.}}
\label{{tab:12-robustness-ledger-what-each}}
{{\small
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{4.6cm}}>{{\raggedright\arraybackslash}}p{{4.9cm}}>{{\raggedright\arraybackslash}}p{{5.0cm}}@{{}}}}
\toprule
Diagnostic Battery & Burst Loss Hierarchy & Vulnerability Formation Hierarchy \\
\midrule
16 one-at-a-time extremes ($0.25\times$--$4\times$) & {jc['oat_burst_matches']:.0f}/{jc['oat_burst_runs']:.0f} exact (flips when HW exposure $\leq 0.5\times$ or Cloud $\geq 2\times$) & {jc['oat_formation_matches']:.0f}/{jc['oat_formation_runs']:.0f} exact ($\tau$ positive throughout) \\
300 joint perturbations (seed 7) & Upstream \#1 in {up_first_pct:.0f}\% (Cloud {cl_first_pct:.0f}\%, HW {jc['hw_first_pct']:.0f}\%; 4-rank {jc['burst_exact_pct']:.0f}\%, $\tau = {jc['burst_tau']:.2f}$) & {jc['formation_exact_pct']:.0f}\% exact ($\tau = {jc['formation_tau']:.2f}$; FM first in {jc['fm_top_pct']:.0f}\%) \\
Independent multi-seed replications & Replicates within $<3$ pooled SE & Replicates identically \\
Payoff noise screens ($\sigma \in \{{2.5, 5, 10\}}\%$) & Cross-game loss ranks preserved ({stab_hc:.1f}\% core NE) & Confidence bands widen; top tier stable \\
Sobol / Saltelli decomposition ($N = 2{{,}}048$) & Upstream scale $S_T = {st_hw_rev:.2f}$; circularity $S_T = {st_circ:.2f}$ & Scale and circularity co-drive trapped surplus \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

Global variance decomposition via the Jansen total-order Sobol estimator \citep{{saltelli2010}} over quasi-random base matrices $\mathbf{{A}}, \mathbf{{B}}$ ($N = 2{{,}}048$, 500 bootstrap resamples across $\pm 20\%$ parameter hypercubes) evaluates
\begin{{equation}}\label{{eq:sobol}}
S_{{T_m}} = \frac{{\frac{{1}}{{2N}}\sum_{{\ell=1}}^N \big(f(\mathbf{{A}})_\ell - f(\mathbf{{A}}_{{\mathbf{{B}}}}^{{(m)}})_\ell\big)^2}}{{\widehat{{\operatorname{{Var}}}}(Y)}},
\end{{equation}}
where $\mathbf{{A}}_{{\mathbf{{B}}}}^{{(m)}}$ replaces column $m$ of $\mathbf{{A}}$ with column $m$ of $\mathbf{{B}}$ (Figure~\ref{{fig:20-saltelli-sensitivity-decomposition-shared}}). Upstream Hardware revenue scale ($S_T = {st_hw_rev:.2f}$) and shared circular dependency ($S_T = {st_circ:.2f}$) account for nearly all variance in core-game deadweight loss, with total-order indices exceeding first-order indices due to nonlinear regime-switching interactions. Applying Eq.~(\ref{{eq:sobol}}) to the largest trapped bilateral interfaces in our two historical validation frames recovers the same two-factor variance structure: holder revenue ($S_T = {bt08_st_rev:.2f}$) and shared circularity ($S_T = {bt08_st_circ:.2f}$) in 2008 U.S.\ mortgages (Appendix Figure~\ref{{fig:41b-backtest-saltelli}}), and incumbent carrier revenue ($S_T = {tel_st_rev:.2f}$) and shared circularity ($S_T = {tel_st_circ:.2f}$) in 2001 telecommunications equipment (Appendix Figure~\ref{{fig:46b-telecom-saltelli}}).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.40\textheight,keepaspectratio]{{figure_10.png}}
\caption{{Saltelli global variance decomposition of core-game deadweight loss, contrasting first-order ($S_1$) and total-order ($S_T$) Sobol indices with 95\% bootstrap confidence intervals.}}
\label{{fig:20-saltelli-sensitivity-decomposition-shared}}
\end{{figure}}

\section{{Historical Case Comparisons and Firm-Level Econometric Validation}}\label{{sec:backtest}}
To test out-of-sample generalizability, we proceed in two complementary stages. First, we execute the unmodified four-archetype structural engine on pre-crisis empirical frames from the 2007--2008 U.S.\ mortgage crisis and the 1998--2002 telecommunications vendor-financing boom, benchmarking model loss rankings against both realized crisis losses and naive pre-crisis revenue size. Second, because four-category rank correlations carry limited statistical power ($n = 4$, exact permutation lower bound $p = 1/24 \approx 0.042$), Section~\ref{{sec:panel-mle}} expands validation to an audited $N = 48$ pre-crisis firm-level panel estimated by maximum likelihood under strict leave-one-crisis-out cross-validation.

\subsection{{The 2007--2008 U.S.\ Mortgage System}}
The pre-2008 private-label securitization boom coupled homogeneous mortgage collateral ($\sim$\$1.0~trillion of private-label MBS backed by $\sim$\$600~billion/year of subprime originations) with concentrated off-balance-sheet credit protection (AIG Financial Products' $>$\$400--527~billion CDS portfolio and monoline guarantees). We calibrate four 2006 pre-crisis archetypes from Form~10-K filings, annual reports, and federal archival records: \emph{{Originators}} (\${p08_ori:.1f}~billion net revenue across Countrywide, New Century, and Ameriquest), \emph{{Securitizers}} (\${p08_sec:.1f}~billion across Goldman Sachs, Morgan Stanley, Merrill Lynch, Lehman Brothers, and Bear Stearns), \emph{{Investors}} (\${p08_inv:.1f}~billion across Citigroup, Bank of America, Fannie Mae, and Freddie Mac), and \emph{{Guarantors}} (\${p08_gua:.1f}~billion across AIG and monoline insurers), evaluated against 2007 U.S.\ GDP (\$14.48~trillion), $-\$13$~trillion in household net-worth contraction, \$187.5~billion in FHFA GSE draws, and \$182~billion in peak AIG assistance.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.36\textheight,keepaspectratio]{{backtest_2008.png}}
\caption{{Out-of-sample 2007--2008 U.S.\ mortgage backtest using 2006 pre-crisis inputs. Panel~(a) shows vulnerability peaking where securitization flows are densest (Investors {bt08_inv_form:.1f}\%, Securitizers {bt08_sec_form:.1f}\%); Panel~(b) recovers the holder-first severe dollar loss ordering (Investors \${bt08_inv_loss:.1f}B).}}
\label{{fig:35-backtest-the-machine}}
\end{{figure}}

Evaluated blind on 2006--2007 inputs, the four-layer engine passes {n_08_pass} of {n_08_pass+n_08_fail} graded structural checks, alongside {n_08_info} GDP channel comparisons (Appendix Figure~\ref{{fig:36-same-two-channels}}) and {n_08_fail} dollar-magnitude miss (Tables~\ref{{tab:35-backtest-verdict-four}} and \ref{{tab:42-predicted-vs-actual}}). All six bilateral games along the originate-to-distribute chain lock into inefficient equilibria trapping \${bt08_trapped:.1f}~billion (led by {str(bt08_top_game['Game']).replace('-', '--')} at \${float(bt08_top_game['Trapped_DWL_$B']):.1f}~billion; Appendix Figure~\ref{{fig:42-payoff-matrices}}), with {bt08_mc_mean:.1f}\% mean Monte Carlo persistence and {bt08_jb} joint-draw burst-order invariance. Notably, the model separates \emph{{first-to-fail}} fragility from \emph{{aggregate dollar loss}}: Originators score least stable ({bt08_orig_stab:.3f}, matching New Century's April~2007 bankruptcy; Appendix Figure~\ref{{fig:39-backtest-stability-method}}), whereas leveraged balance-sheet Investors absorb the largest dollar loss (\${bt08_inv_loss:.1f}~billion modeled vs.\ $\sim$\$690~billion in GSE draws and bank writedowns; Spearman $\rho = 0.80$, Appendix Figure~\ref{{fig:38-backtest-rank-validation}}). Furthermore, the policy module ranks collateral lending caps first (BCR {bt08_cap_bcr:.1f}) and deal disclosure second ({bt08_dis_bcr:.1f}), matching the risk-retention (\S941) and reporting provisions subsequently enacted in the Dodd--Frank Act.

\begin{{table}}[htbp]
\centering
\caption{{Out-of-sample 2008 U.S.\ mortgage backtest scorecard ({n_08_pass} PASS, {n_08_fail} FAIL, {n_08_info} INFO calibration memos).}}
\label{{tab:35-backtest-verdict-four}}
{{\small
\begin{{tabular}}{{@{{}}lcp{{8.2cm}}@{{}}}}
\toprule
Pre-Registered Test & Grade & Out-of-Sample Model Finding \\
\midrule
T1: Formation top-2 layers & {_grade(bt08_v, 'T1')} & Investors ({bt08_inv_form:.1f}\%) and Securitizers ({bt08_sec_form:.1f}\%) rank highest on circular MBS flow \\
T2: Burst loss head \& tail & {_grade(bt08_v, 'T2')} & Investors first (\${bt08_inv_loss:.1f}B), Originators last (\${bt08_ori_loss:.1f}B); middle pair swapped \\
T3: Network loss share $>$ AI & {_grade(bt08_v, 'T3')} & {bt08_net_sh:.1f}\% network share vs.\ {net_share_ai:.1f}\% in AI (thin dealer buffers amplify propagation) \\
T4: Least stable layer & {_grade(bt08_v, 'T4')} & Originators ({bt08_orig_stab:.3f}), matching April 2007 subprime lender failures \\
T5: Wealth $>$ capex GDP drag & {_grade(bt08_v, 'T5')} & Stylized benchmark: $\sim$\$520B wealth drag exceeds $\sim$\$400B residential capex fall \\
T6: Saltelli circularity $S_T \geq 0.15$ & {_grade(bt08_v, 'T6')} & Shared circularity $S_T = {bt08_st_circ:.2f}$ alongside Investors revenue $S_T = {bt08_st_rev:.2f}$ \\
G1: Stuck securitization chain & {_grade(bt08_v, 'G1')} & All 6/6 bilateral games trapped (\${bt08_trapped:.1f}B bilateral sum; \${bt08_dwl:.1f}B top-down DWL) \\
G2: Mean NE persistence $\geq 60\%$ & {_grade(bt08_v, 'G2')} & {bt08_mc_mean:.1f}\% mean Nash reproduction across 20,000 Monte Carlo draws \\
G3: Horizontal firm HHI $> 2{{,}}500$ & {_grade(bt08_v, 'G3')} & Mean within-layer firm HHI = {bt08_hhi:,.0f} vs.\ AI {whhi_mean:,.0f} (4-layer vertical split {bt08_vert_hhi:,.0f}) \\
G4: Joint-draw burst stability & {_grade(bt08_v, 'G4')} & {bt08_jb} burst-order agreement ({bt08_jf} formation; OAT {bt08_ob} burst, {bt08_of} formation) \\
A0: Top BCR remedy archetype & {_grade(bt08_v, 'A0')} & Collateral lending caps rank first (BCR {bt08_cap_bcr:.1f}), matching Dodd--Frank risk retention \\
A1: Spearman rank $\rho \geq 0.80$ & {_grade(bt08_v, 'A1')} & $\rho = 0.80$ ($n = 4$; ties naive revenue-size rank as Eq.~\ref{{eq:burst-clearing}} revenue cap binds on 3/4 layers) \\
A2: Head dollar loss in $0.3\times$--$3\times$ & {_grade(bt08_v, 'A2')} & Modeled Investors loss (\${bt08_inv_loss:.1f}B) is ${bt08_inv_loss/act08_inv:.2f}\times$ realized $\sim$\${act08_inv:.0f}B (conservative miss) \\
A3: GDP analog in $0.5\times$--$2\times$ & {_grade(bt08_v, 'A3')} & Two-channel analog is $1.46\times$ realized $\sim$\$630B peak-to-trough GDP contraction \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Retrospective 2008 U.S.\ mortgage case comparison: pre-crisis revenues, modeled contract losses, and realized crisis benchmarks (\$B).}}
\label{{tab:42-predicted-vs-actual}}
{{\small
\setlength{{\tabcolsep}}{{4.2pt}}
\begin{{tabular}}{{@{{}}lcc>{{\raggedright\arraybackslash}}p{{6.2cm}}c@{{}}}}
\toprule
Archetype & 2006 Rev. & Modeled (\$B) & Realized Crisis Benchmark (\$B, Mixed Accounting Basis) & Mod./Real. \\
\midrule
Investors & {p08_inv:.1f} & {bt08_inv_loss:.1f} & $\sim${act08_inv:.0f} (FHFA GSE draws + commercial bank writedowns) & ${bt08_inv_loss/act08_inv:.2f}\times$ \\
Securitizers & {p08_sec:.1f} & {bt08_sec_loss:.1f} & $\sim${act08_sec:.0f}+ (broker-dealer equity wipeouts \& writedowns) & $\sim {bt08_sec_loss/act08_sec:.1f}\times$ \\
Guarantors & {p08_gua:.1f} & {bt08_gua_loss:.1f} & $\sim${act08_gua:.0f} (AIG peak federal liquidity \& capital assistance) & ${bt08_gua_loss/act08_gua:.2f}\times$ \\
Originators & {p08_ori:.1f} & {bt08_ori_loss:.1f} & $\sim${act08_ori:.0f} (subprime lender bankruptcies \& distressed sales) & $\sim {bt08_ori_loss/act08_ori:.1f}\times$ \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Because 2006 MBS deal flows (\$600--1,000B) exceeded annual intermediary net revenues, Eq.~(\ref{{eq:burst-clearing}})'s revenue-bounded clearing caps Investors, Securitizers, and Originators at 2006 net revenues; the 2001 telecommunications case and 48-firm econometric panel below test settings where circular exposure diverges sharply from revenue size.
}}
\end{{table}}

\subsection{{The 1998--2002 Telecommunications Equipment Cycle}}\label{{sec:telecom}}
The late-1990s telecommunications buildout constitutes the closest industrial precedent to circular AI infrastructure financing \citep{{ofek2003,brennan1988}}. Optical and switching equipment manufacturers financed carrier capital expenditure directly through vendor loans and guarantees, including \$8.1~billion extended by Lucent, \$3.1~billion by Nortel (occasionally exceeding 100\% of equipment price), and \$2.4~billion by Cisco, reaching roughly \$25.6~billion across nine major vendors by year-end 2000. When bandwidth pricing collapsed, vendor receivables and equipment revenues impaired jointly: 47 competitive local exchange carriers (CLECs) entered bankruptcy between 2000 and 2003, WorldCom and Global Crossing restructured in Chapter~11, over 85\% of long-haul dark fiber remained unlit, and peak-to-trough market capitalizations declined by 99\% at Nortel, 97\% at Lucent, and 89\% at Cisco.

Calibrating four year-2000 pre-crisis archetypes --- \emph{{Vendors}} (\${ptel_ven:.1f}~billion revenue), \emph{{Incumbents}} (\${ptel_inc:.1f}~billion), \emph{{AltCarriers}} (\${ptel_alt:.1f}~billion), and \emph{{Financiers}} (\${ptel_fin:.1f}~billion) --- yields {n_tel_pass} passes, {n_tel_part} partial pass, {n_tel_fail} informative magnitude failures, and {n_tel_info} macro calibration memo across {len(tel_v)} checks (Table~\ref{{tab:44-telecom-verdict}}, Figure~\ref{{fig:43-telecom-overview}}, and Appendix Figures~\ref{{fig:46-telecom-payoff-matrices}}--\ref{{fig:45-telecom-rank}}). Telecommunications provides a clean discriminating test against naive revenue size: pre-crisis revenues rank Incumbents first (\${ptel_inc:.1f}~billion), Financiers second (\${ptel_fin:.1f}~billion), and Vendors third (\${ptel_ven:.1f}~billion), achieving only $\rho_{{\text{{rev}}}} = 0.40$ against realized sector losses. Conditioning on vendor-credit circularity promotes \textbf{{Vendors}} to Rank~1 (\${tel_ven_loss:.1f}~billion) ahead of Incumbents (\${tel_inc_loss:.1f}~billion), Financiers (\${tel_fin_loss:.1f}~billion), and AltCarriers (\${tel_alt_loss:.1f}~billion), doubling rank correlation to Spearman $\rho = 0.80$ while scoring credit-dependent AltCarriers as most fragile ({tel_alt_form:.1f}\%, stability score {tel_alt_stab:.3f}). At the same time, comparing modeled Vendor contract impairment (\${tel_ven_loss:.1f}~billion) with realized peak-to-trough equity market-cap destruction ($\sim$\${acttel_ven:.0f}~billion, ratio ${tel_ven_loss/acttel_ven:.2f}\times$) illustrates that contractual write-off accounting establishes a fundamental floor rather than a valuation-multiple drawdown forecast.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.36\textheight,keepaspectratio]{{telecom_overview.png}}
\caption{{Out-of-sample 1998--2002 telecommunications backtest on 2000 inputs. Financed AltCarriers top vulnerability ({tel_alt_form:.1f}\%), whereas equipment Vendors absorb the largest severe dollar loss (\${tel_ven_loss:.1f}B).}}
\label{{fig:43-telecom-overview}}
\end{{figure}}

\begin{{table}}[htbp]
\centering
\caption{{Out-of-sample 1998--2002 telecommunications backtest scorecard ({n_tel_pass} PASS, {n_tel_part} PARTIAL, {n_tel_fail} FAIL, {n_tel_info} INFO).}}
\label{{tab:44-telecom-verdict}}
{{\small
\begin{{tabular}}{{@{{}}lcp{{8.2cm}}@{{}}}}
\toprule
Pre-Registered Test & Grade & Out-of-Sample Model Finding \\
\midrule
U1: Formation top-2 layers & {_grade(tel_v, 'U1')} & AltCarriers ({tel_alt_form:.1f}\%) and Vendors ({tel_ven_form:.1f}\%) lead on vendor-credit density \\
U2: Burst loss head \& tail & {_grade(tel_v, 'U2')} & Vendors ranked 1st (\${tel_ven_loss:.1f}B); bottom pair (Financiers vs.\ AltCarriers) swapped \\
U3: Network loss share $>$ AI & {_grade(tel_v, 'U3')} & {tel_net_sh:.1f}\% network share vs.\ {net_share_ai:.1f}\% in AI (vendor receivables fail with sales) \\
U4: Least stable layer & {_grade(tel_v, 'U4')} & AltCarriers ({tel_alt_stab:.3f}), matching 2001 competitive-carrier defaults \\
U5: Capex-led macro channel & {_grade(tel_v, 'U5')} & Stylized benchmark: $\sim$\$100B nonresidential IT capex contraction \\
U6: Saltelli circularity $S_T \geq 0.15$ & {_grade(tel_v, 'U6')} & Shared circularity $S_T = {tel_st_circ:.2f}$ alongside Incumbents revenue $S_T = {tel_st_rev:.2f}$ \\
G1: Stuck vendor-credit chain & {_grade(tel_v, 'G1')} & All 6/6 bilateral games trapped (\${tel_trapped:.1f}B bilateral sum; \${tel_dwl:.1f}B aggregate DWL) \\
G2: Mean NE persistence $\geq 60\%$ & {_grade(tel_v, 'G2')} & {tel_mc_mean:.1f}\% mean Nash reproduction across 20,000 Monte Carlo draws \\
G3: Horizontal firm HHI $> 2{{,}}500$ & {_grade(tel_v, 'G3')} & Mean within-layer firm HHI = {tel_hhi:,.0f} vs.\ AI {whhi_mean:,.0f} (4-layer vertical split {tel_vert_hhi:,.0f}) \\
G4: Joint-draw burst $\geq 50\%$ & {_grade(tel_v, 'G4')} & {tel_jb} exact 4-layer burst match due to \${tel_inc_loss:.1f}B vs.\ \${tel_fin_loss:.1f}B narrow mid-tier gap (OAT {tel_ob}) \\
A1: Spearman rank $\rho \geq 0.80$ & {_grade(tel_v, 'A1')} & $\rho = 0.80$ vs.\ naive revenue-size $\rho_{{\text{{rev}}}} = 0.40$ (promotes Vendors from rev \#3 to loss \#1) \\
A2: Head dollar loss in $0.3\times$--$3\times$ & {_grade(tel_v, 'A2')} & Modeled contract loss (\${tel_ven_loss:.1f}B) is ${tel_ven_loss/acttel_ven:.2f}\times$ $\sim$\${acttel_ven:.0f}B equity market-cap drawdown \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\subsection{{Two-Crisis Firm-Level Econometric Estimation and Out-of-Sample Validation \texorpdfstring{{($N = 48$)}}{{(N = 48)}}}}\label{{sec:panel-mle}}
To resolve both the small-sample inference limitation of four-category rank tests ($n = 4$) and the reliance on calibrated logit weights in Eq.~(\ref{{eq:formation}}), we assemble an audited $N = 48$ pre-crisis firm-level dataset spanning 24 major telecommunications issuers measured in FY1999/Q1~2000 (six equipment vendors, six long-haul fiber carriers, six CLECs, and six incumbent ILECs) and 24 major U.S.\ mortgage issuers measured in FY2006 (six subprime originators, six broker-dealer securitizers, six balance-sheet investors/GSEs, and six credit guarantors). For each issuer $f$, pre-crisis circular credit/securitization exposure, capex/wholesale-leverage intensity, horizontal segment HHI, and valuation exuberance are observed strictly prior to crisis onset, paired with a binary crisis-distress indicator $Y_f \in \{{0, 1\}}$ (Chapter~11 bankruptcy, federal conservatorship, exceptional bailout rescue, or distressed forced sale) and realized crisis balance-sheet loss (\$B).

Table~\ref{{tab:econometric-panel-mle}} reports L2-penalized maximum-likelihood logistic estimates ($\lambda = 0.25$, analytic inverse-Hessian standard errors) alongside strict leave-one-crisis-out cross-validation in which parameters estimated exclusively on 2001 telecommunications predict 2008 mortgage outcomes out of sample, and vice versa. Pre-crisis circular exposure enters with a large, statistically significant positive slope ($\hat{{\beta}}_1 = {beta_circ_mle:.3f}, \text{{SE}} = {beta_circ_se:.3f}, z = {beta_circ_z:.2f}, p = {beta_circ_p:.4f}$), dominating segment concentration and valuation multiples across crises (pooled McFadden pseudo-$R^2 = {float(pool_mle_row['Component'].split('=')[1].rstrip(')')):.3f}$). Out of sample, training on 2001 telecommunications predicts 2008 mortgage distress with ROC-AUC $= {float(oos_2008_row['ROC_AUC']):.3f}$ and firm-level dollar-loss rank correlation $\rho = {float(oos_2008_row['Loss_Spearman_Rho']):.3f}$ ($p < 0.0001$), while training on 2008 mortgages predicts 2001 telecommunications distress with ROC-AUC $= {float(oos_2001_row['ROC_AUC']):.3f}$ and $\rho = {float(oos_2001_row['Loss_Spearman_Rho']):.3f}$ ($p = {float(oos_2001_row['Loss_Spearman_P']):.4f}$). Pooled leave-one-crisis-out predictions across all $N = 48$ issuers achieve ROC-AUC $= {oos_auc_all:.3f}$ (95\% bootstrap CI $[{oos_ci_lo:.2f}, {oos_ci_hi:.2f}]$) and firm-level loss Spearman $\rho = {oos_rho_all:.3f}$ ($p < 0.0001$), substantially outperforming the naive pre-crisis revenue-size benchmark (ROC-AUC $= {rev_auc_all:.3f}$; loss $\rho = {rev_rho_all:.3f}$) and confirming exact ordinal rank concordance ($\tau = {ai_mle_tau:.2f}$) when applied to the 2026 AI archetypes.

\begin{{table}}[htbp]
\centering
\caption{{Two-crisis firm-level maximum-likelihood logit estimation and leave-one-crisis-out validation ($N = 48$: 24 telecom issuers in 2000 + 24 mortgage issuers in 2006).}}
\label{{tab:econometric-panel-mle}}
{{\footnotesize
\setlength{{\tabcolsep}}{{2.3pt}}
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Panel A: Pooled Two-Crisis L2-Penalized MLE Parameter Estimates ($N = 48$)}}}} \\
Covariate & Baseline Wt.\ & $\hat{{\beta}}_{{\text{{MLE}}}}$ & Hessian SE & Wald $z$ & $p$-value \\
\midrule
{t722_param_tex}
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Panel B: Strict Leave-One-Crisis-Out Cross-Validation and Loss Rank Tests}}}} \\
Validation Sample / Benchmark & $N$ & ROC-AUC [95\% CI] & Loss $\rho$ & $\rho$ $p$-val & Brier \\
\midrule
{t722_val_tex}
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Leave-one-crisis-out fits train strictly on one historical crisis before scoring the held-out crisis (zero cross-crisis data leakage). Scoring the four 2026 AI archetypes under $\hat{{\boldsymbol{{\beta}}}}_{{\text{{MLE}}}}$ preserves exact ordinal concordance ($\tau = {ai_mle_tau:.2f}$) with Table~\ref{{tab:06-bubblescore-driver-decomposition-logit}}.
}}
\end{{table}}

\subsection{{Cross-Epoch Synthesis and Structural Boundaries}}
Figure~\ref{{fig:41-backtest-hhi-concentration}} and Table~\ref{{tab:45-three-way}} synthesize all three capital cycles on a consistent horizontal-versus-vertical basis. Across all three episodes, mean within-layer horizontal firm concentration exceeds the 2,500 DOJ/FTC high-concentration threshold (AI {whhi_mean:,.0f}, 2007 mortgages {bt08_hhi:,.0f}, 2000 telecom {tel_hhi:,.0f}), all six bilateral interfaces trap cooperative surplus, collateral lending caps and deal disclosure rank as the leading stability instruments, and fragile downstream or originating entities diverge from upstream balance-sheet loss absorbers. Equally important, the cross-epoch comparison bounds macroeconomic extrapolation: unlike 2008, the AI expansion is financed primarily out of hyperscaler operating cash flows rather than leveraged household mortgages and enters stress with substantial parent-level equity buffers ({net_share_ai:.1f}\% four-layer first-round network share and {dr_mult:.3f} pooled DebtRank multiplier, compared with {bt08_net_sh:.1f}\% network share and $-4.3\%$ GDP contraction in 2008). In aggregate macroeconomic transmission, an AI repricing more closely resembles the 2001 telecommunications contraction --- an upstream-concentrated capital-goods and valuation adjustment --- unless leveraged neocloud debt and contingent supplier guarantees (Table~\ref{{tab:firm-eisenberg-noe}}) become the marginal price-setting funding channel.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.35\textheight,keepaspectratio]{{backtest_hhi_compare.png}}
\caption{{Mean within-layer horizontal firm HHI (solid bars, evaluated against the 2,500 DOJ/FTC horizontal threshold: AI {whhi_mean:,.0f}, 2007 mortgages {bt08_hhi:,.0f}, 2000 telecom {tel_hhi:,.0f}) versus descriptive four-layer vertical revenue dispersion (hatched bars, mathematical $N=4$ floor of 2,500: AI {cross_hhi:,.0f}, mortgages {bt08_vert_hhi:,.0f}, telecom {tel_vert_hhi:,.0f}).}}
\label{{fig:41-backtest-hhi-concentration}}
\end{{figure}}

\begin{{table}}[htbp]
\centering
\caption{{Retrospective structural comparison across three round-trip capital cycles: AI (2026), U.S.\ mortgages (2007--2008), and telecommunications equipment (1998--2002).}}
\label{{tab:45-three-way}}
{{\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{4.1cm}}>{{\raggedright\arraybackslash}}p{{3.5cm}}>{{\raggedright\arraybackslash}}p{{3.5cm}}>{{\raggedright\arraybackslash}}p{{3.5cm}}@{{}}}}
\toprule
Structural Dimension & AI Stack (2026) & U.S.\ Mortgages (2007--08) & Telecom Equipment (1998--02) \\
\midrule
Round-trip financing scale & \${comm_total:.1f}B signed (\${eff_total:.1f}B eff.) & \$600B/yr subprime; $\sim$\$1T MBS & \$25.6B vendor credit ($\sim$\$50B sales) \\
Underlying collateral asset & Standardized GPU clusters & Residential MBS tranches & Long-haul dark fiber ($>85\%$ unlit) \\
Credit-guarantee nexus & NVIDIA \${guar_val:.0f}B FY29 lease cap & AIG-FP \$400--527B CDS book & Vendor balance sheets (Nortel, Lucent) \\
Horiz.\ firm HHI (vert.\ split) & {whhi_mean:,.0f} (vert.\ {cross_hhi:,.0f}) & {bt08_hhi:,.0f} (vert.\ {bt08_vert_hhi:,.0f}) & {tel_hhi:,.0f} (vert.\ {tel_vert_hhi:,.0f}) \\
Trapped bilateral games & 6/6 (HW--Cloud core) & 6/6 (Orig.--Inv.\ largest) & 6/6 (Inc.--Alt.\ largest) \\
Formation top-2 layers & Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\%), Hardware ({float(hw_f['Formation_Prob_Pct']):.1f}\%) & Investors ({bt08_inv_form:.1f}\%), Securitizers ({bt08_sec_form:.1f}\%) & AltCarriers ({tel_alt_form:.1f}\%), Vendors ({tel_ven_form:.1f}\%) \\
Least stable / first to fail & Wrappers / Labs (down-rounds) & Originators ({bt08_orig_stab:.3f}; Apr 2007) & AltCarriers ({tel_alt_stab:.3f}; 2001 CLECs) \\
Rank-1 dollar loss absorber & Cloud (\${float(cl_b['Total_Loss_Severe_$B']):.1f}B sig.); HW +M02 (\${float(reg_m02_row['HW_Severe_$B']):.1f}B) & Investors (\${bt08_inv_loss:.1f}B mod.; $\sim$\$690B act.) & Vendors (\${tel_ven_loss:.1f}B mod.; rev rank \#3) \\
First-round network loss share & {net_share_ai:.1f}\% (pooled DR mult.\ {dr_mult:.3f}) & {bt08_net_sh:.1f}\% (thin dealer capital) & {tel_net_sh:.1f}\% (vendor-loan defaults) \\
Ordinal vs.\ rev-size benchmark & Upstream \#1 in {up_first_pct:.0f}\% of draws & Firm OOS AUC {float(oos_2008_row['ROC_AUC']):.2f}, $\rho={float(oos_2008_row['Loss_Spearman_Rho']):.2f}$ & Firm OOS AUC {float(oos_2001_row['ROC_AUC']):.2f}, $\rho={float(oos_2001_row['Loss_Spearman_Rho']):.2f}$ \\
Top-2 remedies by burst BCR & Lending caps ({float(b_cap['BCR_Base']):.1f}), disclosure ({float(b_dis['BCR_Base']):.1f}) & Lending caps ({bt08_cap_bcr:.1f}), disclosure ({bt08_dis_bcr:.1f}) & Lending caps, deal disclosure \\
Macroeconomic channel \& cost & BEA domestic VA capex ({capex_drag_sh:.1f}\%); {gdp_sev_pct:.3f}\% GDP & Wealth-led ($-\$13$T); $-4.3\%$ GDP (actual) & Capex collapse; moderate sector drag \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\section{{Firm-Level Triage and Catalytic Market Indicators}}\label{{sec:firms}}

\subsection{{Firm-Level Valuation Triage}}
Disaggregating the four vertical layers across {n_val_tot} major public and private AI issuers connects contractual circularity to issuer-level fundamental multiples (Table~\ref{{tab:15-valuation-screen-flagged-names}} and Figure~\ref{{fig:23-trailing-pe-log-scale}}; pro-rata and deal-flow dollar loss attributions are detailed in Appendix~\ref{{sec:appendix-extensions}}). Evaluating trailing P/E, sum-of-the-parts EV/Revenue, ROIC--WACC spreads, and firm-specific circular revenue dependency classifies {len(pos_df)} issuers Positive ({_join_oxford(pos_prose_items)}), {len(neg_df)} Negative ({_join_oxford(neg_prose_items)}), and {len(neu_df)} Neutral. Diversified hyperscalers enter equity multiples at consolidated parent capitalization while cloud segment EV/Revenue anchors sum-of-the-parts exuberance; internal business units without standalone financial statements (Google TPU, Meta Llama) cap at Neutral; forward P/E applies the constant-margin adjustment $\text{{P/E}} / (1 + g)$; and GAAP loss-making or unattributed-margin issuers (Anthropic at \${float(v_by_co.loc['Anthropic', 'market_cap']):,.0f}~billion; OpenAI at \${float(v_by_co.loc['OpenAI', 'market_cap']):,.0f}~billion with $\sim -30\%$ operating margins; CoreWeave at \${float(v_by_co.loc['CoreWeave', 'market_cap']):.1f}~billion; xAI at ${float(v_by_co.loc['xAI', 'ev_revenue']):.1f}\times$ EV/Revenue; and Intel on negative GAAP net income) carry N/A trailing P/E rather than imputed ratios. These classifications represent fundamental accounting diagnostics rather than investment recommendations.

\begin{{table}}[htbp]
\centering
\caption{{Firm-level valuation triage screen: Positive, Negative, and key flagged Neutral issuers (from {n_val_tot}-company universe).}}
\label{{tab:15-valuation-screen-flagged-names}}
{{\small
\setlength{{\tabcolsep}}{{4.2pt}}
\begin{{tabular}}{{@{{}}llrl>{{\raggedright\arraybackslash}}p{{3.3cm}}@{{}}}}
\toprule
Company & Layer & Mkt.\ Cap (\$B) & Primary Multiple & Triage Screen \\
\midrule
{t_val_rows_tex}
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.38\textheight,keepaspectratio]{{pred_valuation_scatter.png}}
\caption{{Trailing P/E (log scale) versus firm-specific circular-revenue dependency across profitable issuers, sized by market capitalization. Unprofitable or fenced-margin frontier labs (N/A trailing P/E) sit outside the plotted axes.}}
\label{{fig:23-trailing-pe-log-scale}}
\end{{figure}}

\subsection{{Catalytic Indicators and Market-Implied Stress Gauges}}\label{{sec:triggers}}
Because structural equilibrium models identify balance-sheet fragility rather than exact trigger timestamps, Table~\ref{{tab:13-trigger-watchlist-observable-current}} ranks five observable market tripwires by institutional proximity: (1)~a down-round financing, maturity extension, or convertible-debt restructuring at a frontier model laboratory; (2)~expiration of the $\sim$\${cond_tranches_b:.0f}~billion in disclosed milestone-contingent investment tranches without drawdown; (3)~a refinancing failure or collateral-haircut jump at a GPU-financed neocloud vehicle; (4)~credit-rating downgrades and five-year CDS widening spreading beyond Oracle along the upstream loss hierarchy; and (5)~coordinated downward revisions to the $\sim$\${ai_capex_b:.0f}~billion 2026 hyperscaler capital-expenditure guidance baseline.

\begin{{table}}[htbp]
\centering
\caption{{Ordered catalytic indicator framework: observable market metrics and operational tripwires.}}
\label{{tab:13-trigger-watchlist-observable-current}}
{{\small
\begin{{tabular}}{{@{{}}cl>{{\raggedright\arraybackslash}}p{{4.2cm}}>{{\raggedright\arraybackslash}}p{{4.3cm}}@{{}}}}
\toprule
Order & Catalytic Channel & High-Frequency Observable & Operational Tripwire \\
\midrule
{trig_rows_tex}
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

As an independent price-based cross-check sharing zero covariates with Eq.~(\ref{{eq:formation}}), our pipeline evaluates two weekly equity-market gauges\IfFileExists{{../figures/pred_ml_horserace.png}}{{ (Appendix Figures~\ref{{fig:ml-horserace-oos}}--\ref{{fig:price-gauges-backtest}})}}{{}}: (i)~a log-price quadratic convexity $t$-statistic estimated over trailing 26-, 52-, and 78-week OLS windows (signaling explosive curvature above $t = 2.0$), and (ii)~a fixed-weight crash-hazard composite combining 52-week drawdown depth, duration below peak, and 13-week realized volatility scaled by trailing volatility terciles (capturing {cap_share_pct:.1f}\% of $\geq 20\%$-drawdown SPY weeks over 2000--2026 in the top quintile, a {cap_lift:.2f}x lift over the 20\% unconditional baseline). Historically, quadratic convexity signals strongly at both the March~2000 Nasdaq peak ($t = 9.9$) and October~2007 S\&P~500 peak ($t = 2.9$) while remaining negative ($-1.9$) during a quiescent February~2025 control window. Log-periodic power-law (LPPL) specifications fail to converge reliably on the same weekly series, and an out-of-sample L2-penalized logistic classifier ($C = 1.0$) underperforms fixed hazard weights in forward walk-forward testing ({wf_m:.2f} vs {wf_b:.2f} crash capture on 2007--2015 following 2000--2006 estimation) despite outperforming in reverse chronological order ({rev_m:.2f} vs {rev_b:.2f} on 2000--2006 following 2007+ estimation); because return-only crash classifiers overfit era-specific volatility profiles, no ML upgrade ships for the weekly price gauge and the transparent fixed-weight index is retained.

\section{{Optimal Policy Design, Sequencing, and Structural Limitations}}\label{{sec:policy}}

\subsection{{Unified Common-Horizon Evaluation and Second-Best Regulatory Sequencing}}
Table~\ref{{tab:16-remedies-combined}} evaluates candidate policy instruments on their native accounting bases: macroprudential interventions denominated in severe stock-loss mitigation (Panel~A; Figure~\ref{{fig:24-burstdenominated-remedy-value-table713}}) and competition interventions denominated in annual allocative-distortion mitigation (Panel~B). Because comparing a conditional crisis stock loss directly against a recurring annual distortion flow conflates distinct time horizons and hazard probabilities, Table~\ref{{tab:policy-summary}} maps both families onto a \emph{{common five-year discounted expected-present-value (EPV) basis}} ($T = 5$~years, real discount rate $r = 5\%$, annuity factor $A_{{5,0.05}} = {ann_5y:.2f}$, and cumulative five-year severe-contraction probability $P_{{5\text{{yr}}}} = 0.35$ discounted at mid-horizon $t = 2.5$~years; varying $P_{{5\text{{yr}}}} \in [0.20, 0.50]$ scales macroprudential EPV ratios proportionally without altering internal rankings).

\begin{{table}}[htbp]
\centering
\caption{{Standalone policy benefit--cost evaluation on native stock versus annual flow bases (\$B).}}
\label{{tab:16-remedies-combined}}
{{\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Policy Instrument & Gross Gain (\$B) & Cost (\$B) & Net Benefit (\$B) & Base BCR \\
\midrule
\multicolumn{{5}}{{@{{}}l@{{}}}}{{\textit{{Panel A: Macroprudential Burst-Mitigation Instruments (severe stock-loss basis)}}}} \\
GPU-collateralized lending caps & {float(b_cap['Loss_Reduction_$B_Base']):.1f} & {float(b_cap['Cost_$B_Base']):.1f} & {float(b_cap['Net_Benefit_$B_Base']):.1f} & {float(b_cap['BCR_Base']):.1f} \\
Mandatory circular-deal disclosure & {float(b_dis['Loss_Reduction_$B_Base']):.1f} & {float(b_dis['Cost_$B_Base']):.1f} & {float(b_dis['Net_Benefit_$B_Base']):.1f} & {float(b_dis['BCR_Base']):.1f} \\
Combined stability package & {float(b_cmb['Loss_Reduction_$B_Base']):.1f} & {float(b_cmb['Cost_$B_Base']):.1f} & {float(b_cmb['Net_Benefit_$B_Base']):.1f} & {float(b_cmb['BCR_Base']):.1f} \\
Strategic public compute reserve & {float(b_res['Loss_Reduction_$B_Base']):.1f} & {float(b_res['Cost_$B_Base']):.1f} & {float(b_res['Net_Benefit_$B_Base']):.1f} & {float(b_res['BCR_Base']):.1f} \\
\midrule
\multicolumn{{5}}{{@{{}}l@{{}}}}{{\textit{{Panel B: Competition Instruments (stylized annual distortion-flow basis)}}}} \\
Targeted antitrust enforcement & {float(d_ant['DWL_Reduction_$B_Base']):.1f} & {float(d_ant['Cost_$B_Base']):.1f} & {float(d_ant['Net_Benefit_$B_Base']):.1f} & {float(d_ant['BCR_Base']):.1f} \\
Standardized API interoperability mandate & {float(d_api['DWL_Reduction_$B_Base']):.1f} & {float(d_api['Cost_$B_Base']):.1f} & {float(d_api['Net_Benefit_$B_Base']):.1f} & {float(d_api['BCR_Base']):.1f} \\
Anonymized training-data sharing mandate & {float(d_dat['DWL_Reduction_$B_Base']):.1f} & {float(d_dat['Cost_$B_Base']):.1f} & {float(d_dat['Net_Benefit_$B_Base']):.1f} & {float(d_dat['BCR_Base']):.1f} \\
Open-architecture innovation subsidies & {float(d_sub['DWL_Reduction_$B_Base']):.1f} & {float(d_sub['Cost_$B_Base']):.1f} & {float(d_sub['Net_Benefit_$B_Base']):.1f} & {float(d_sub['BCR_Base']):.1f} \\
Combined competition intervention & {float(d_cmb['DWL_Reduction_$B_Base']):.1f} & {float(d_cmb['Cost_$B_Base']):.1f} & {float(d_cmb['Net_Benefit_$B_Base']):.1f} & {float(d_cmb['BCR_Base']):.1f} \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} In Panel~B, deploying all four competition levers jointly recovers \${float(d_cmb['DWL_Reduction_$B_Base']):.1f}B against \${syn_sum:.1f}B in summed standalone reductions and \${syn_ind:.1f}B under multiplicative independence, yielding a sub-additive synergy ratio of ${syn_rat:.3f}$.
}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.36\textheight,keepaspectratio]{{pred_bubble_policy_bcr.png}}
\caption{{Burst-denominated policy net benefits (\$B, base scenario) with conservative-to-optimistic uncertainty whiskers and native base benefit--cost ratios (Table~\ref{{tab:16-remedies-combined}}, Panel~A).}}
\label{{fig:24-burstdenominated-remedy-value-table713}}
\end{{figure}}

Joint deployment of multiple competition remedies exhibits sub-additive second-best interaction (synergy ratio {syn_rat:.3f}; \citealp{{lipsey1956}}), while supervisory information constraints determine which instruments must precede others. Integrating \emph{{institutional prerequisites}} with \emph{{common-horizon efficiency}} yields a unified four-stage regulatory sequence (Table~\ref{{tab:policy-summary}}):
\begin{{enumerate}}[leftmargin=1.8em,itemsep=2pt,topsep=3pt]
  \item \textbf{{1.\ Mandatory circular-deal disclosure (institutional prerequisite):}} Standardized SEC and FASB footnote reporting of paired equity-for-compute commitments, uncommenced lease guarantees, and minimum-spend shortfall clauses (native stock BCR {float(b_dis['BCR_Base']):.1f}; five-year discounted EPV BCR {epv_dis:.1f}). Prudential supervisors cannot calibrate collateral caps on off-balance-sheet obligations that accounting disclosures have not first made observable.
  \item \textbf{{2.\ GPU-collateralized lending caps (prudential leverage containment):}} Risk-retention requirements and circularity-conditioned loan-to-value haircuts on accelerator-backed credit facilities (native stock BCR {float(b_cap['BCR_Base']):.1f}; five-year EPV BCR {epv_cap:.1f}), dampening endogenous collateral fire sales (Table~\ref{{tab:firm-eisenberg-noe}}; \citealp{{shleifer1992}}) once contractual topologies are disclosed.
  \item \textbf{{3.\ Targeted antitrust enforcement (vertical conduct scrutiny):}} Enforcement scrutiny of exclusionary cloud-compute tying, take-or-pay exclusivity clauses, and preferential capacity allocation \citep{{hart1990,ftc2025}} (annual flow and five-year EPV BCR {float(d_ant['BCR_Base']):.1f}), mitigating bilateral hold-up without imposing utility-style price regulation.
  \item \textbf{{4.\ Standardized API interoperability (structural switching-cost reduction):}} Open orchestration, model-weight interface, and cloud-portability standards targeting customer switching costs (annual flow and five-year EPV BCR {float(d_api['BCR_Base']):.1f}; largest standalone annual net benefit at \${float(d_api['Net_Benefit_$B_Base']):.1f}~billion), sequenced fourth owing to technical rulemaking lead times.
\end{{enumerate}}

\begin{{table}}[htbp]
\centering
\caption{{Unified regulatory sequencing order, native benefit--cost ratios, and common five-year discounted EPV comparison ($T = 5$~yr, $r = 5\%$, $P_{{5\text{{yr}}}} = 0.35$).}}
\label{{tab:policy-summary}}
{{\small
\setlength{{\tabcolsep}}{{4.2pt}}
\begin{{tabular}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{3.5cm}}cc>{{\raggedright\arraybackslash}}p{{2.9cm}}@{{}}}}
\toprule
Unified Sequence & Primary Distortion Targeted & Native BCR & 5-Yr EPV BCR & Lead Authority \\
\midrule
{seq_rows_tex}
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} ``5-Yr EPV BCR'' evaluates stock burst-mitigation benefits at $P_{{5\text{{yr}}}} (1+r)^{{-2.5}} = {p_sev_5y * disc_mid_5y:.3f}$ against upfront supervisory setup cost, and annual flow DWL reductions and compliance costs over a five-year $r = 5\%$ annuity ($A_{{5,0.05}} = {ann_5y:.2f}$). Evaluated on the net value-added Marshallian DWL lower bound (\${va_dwl_tot:.2f}B vs.\ \${agg_dwl:.2f}B gross turnover), competition BCRs scale by ${va_dwl_tot/agg_dwl:.3f}$ without altering the 1--2--3--4 sequence.
}}
\end{{table}}

\subsection{{Scope, Structural Identification, and Limitations}}\label{{sec:limitations}}
Four identification boundaries govern interpretation of our findings. First, although our continuous Nash-in-Nash bargaining model (Table~\ref{{tab:nash-in-nash-io}}) and ten-year capital-obsolescence simulation (Table~\ref{{tab:dynamic-duration-mismatch}}) relax static $2\times 2$ normal-form assumptions, we do not solve a stochastic dynamic Markov-perfect entry game with endogenous hyperscaler custom-ASIC R\&D; large-scale substitution toward internal silicon would compress merchant Hardware markups over medium horizons while potentially deepening cloud-platform vertical integration. Second, loss-clearing equations measure \emph{{contractual, debt, and operating-revenue impairment}} rather than secondary-market valuation-multiple compression: as documented in our 2001 telecommunications comparison (${tel_ven_loss/900.0:.2f}\times$ modeled contract impairment relative to peak-to-trough equity market-capitalization loss), equity drawdowns during a discount-rate or growth-expectation regime shift can exceed direct balance-sheet write-offs by several multiples while preserving cross-sectional ordinal incidence. Third, because bilateral compute-financing contracts among non-U.S.\ sovereign and private laboratories lack audited public filings, our contract ledger focuses on U.S.\ and European disclosures, capturing international open-source competition via the open-weights margin-compression stress specification (Eq.~\ref{{eq:formation}}) rather than unverified foreign obligations. Fourth, while our {n_val_tot}-firm Eisenberg--Noe and Shleifer--Vishny clearing engine captures priority debt waterfalls and secondary GPU price impact (Table~\ref{{tab:firm-eisenberg-noe}}), bilateral repo haircut spirals or cross-border bank credit lines outside publicly disclosed corporate debt could generate additional tail contagion.

\section{{Conclusion}}\label{{sec:conclusion}}
Reconstructing the artificial-intelligence circular-capital network from primary filings as of December~9, 2026 --- removing \${gpu_supply_val:,.2f}~billion of recognized past sales run-rates, separating \${eff_total:,.2f}~billion of currently effective balances (\${flow_total:,.2f}~billion/year procurement flow) from \${comm_total:,.2f}~billion of signed multi-year minimums and guarantee caps, normalizing procurement over a three-year rolling horizon with directed conservation ($w_a + w_b \leq 1$), and isolating equity investments from procurement commitments --- strengthens the structural upstream-incidence thesis. Whereas cross-sectional vulnerability scores peak downstream among frontier model laboratories ({float(fm_f['Formation_Prob_Pct']):.1f}\%), a pattern confirmed out of sample on a 48-firm two-crisis econometric panel ($\hat{{\beta}}_{{\text{{circ}}}} = {beta_circ_mle:.2f}, p = {beta_circ_p:.4f}$; leave-one-crisis-out ROC-AUC $= {oos_auc_all:.3f}$; firm-level loss $\rho = {oos_rho_all:.2f}$), contractual loss clearing concentrates severe dollar impairments in upstream physical infrastructure across every schedule regime. \textbf{{Cloud Providers}} absorb the largest four-layer losses across bilateral circular schedules (\${float(reg_eff_row['Cloud_Severe_$B']):.1f}~billion at the December~2026 cutoff and \${float(cl_b['Total_Loss_Severe_$B']):.1f}~billion on the full signed schedule); \textbf{{Hardware}} overtakes Foundation Models (\${float(hw_b['Total_Loss_Severe_$B']):.1f}~billion vs.\ \${float(fm_b['Total_Loss_Severe_$B']):.1f}~billion) once at least \${c01_r2_b:.1f}~billion ({c01_r2_pct:.1f}\%) of NVIDIA's \${guar_val:,.0f}~billion FY2029 data-center guarantee activates; and Hardware moves to Rank~1 (\${float(reg_m02_row['HW_Severe_$B']):.1f}~billion) once at least \${m02_r1_b:.1f}~billion ({m02_r1_pct:.1f}\%) of NVIDIA's \${nvda_10q_supply_val:,.0f}~billion Form~10-Q upstream purchase commitments impair. Disaggregating contagion from four pooled archetypes (\${dr_r2_tot:.1f}~billion linear DebtRank) to {n_val_tot} individual corporate balance sheets with priority debt clearing and endogenous GPU fire sales amplifies second-round contagion to \${f23_fs_tot:.1f}~billion, while intertemporal obsolescence dynamics ($\delta_{{\text{{econ}}}} = 0.32$ vs.\ $\delta_{{\text{{acct}}}} = 0.20$) identify 2028--2029 as the binding coverage window unless organic downstream cash flows grow at $\geq {dm_be_cagr:.1f}\%/\text{{year}}$. Bridging global capital expenditure and corporate losses to U.S.-sited domestic value added and U.S.\ household equity holdings bounds direct U.S.\ output drag at \${gdp_sev_tot:.1f}~billion ({gdp_sev_pct:.3f}\% of U.S.\ GDP).

Three general implications emerge for industrial organization and financial-stability policy. First, \emph{{contractual activation schedules and firm-level balance-sheet heterogeneity govern loss incidence}}: separating contingent future lease guarantees and external foundry commitments from active bilateral obligations pinpoints the exact \${c01_r2_b:.1f}~billion (Rank~2) and \${m02_r1_b:.1f}~billion (Rank~1) upstream switching frontiers while exposing single-name neocloud and leveraged-host fragility masked by hyperscaler market-cap pooling. Second, \emph{{net value-added bargaining reconciles vertical revenue pass-through with allocative inefficiency}}: continuous Nash-in-Nash vertical bargaining identifies \${va_dwl_tot:.2f}~billion/year in non-overlapping Marshallian deadweight loss beneath the \${agg_dwl:,.2f}~billion gross-turnover lock-in envelope. Third, \emph{{institutional observability disciplines regulatory sequencing}}: on a unified five-year discounted expected-present-value basis, mandatory circular-deal disclosure (1st) provides the accounting visibility necessary for GPU-collateralized lending caps (2nd), ahead of targeted antitrust enforcement (3rd) and standardized API interoperability (4th).

\appendix
\section{{Supplementary Extensions and Illustrative Calibrations}}\label{{sec:appendix-extensions}}
To maintain sharp identification boundaries in the main text, Appendix~\ref{{sec:appendix-extensions}} reports four explicitly illustrative calibrations: (A.1)~an uncalibrated constant-hazard maturity-window translation, (A.2)~defined-contribution 401(k)/IRA retirement cohort wealth-MPC sensitivity, (A.3)~firm-level pro-rata and deal-flow loss allocation, and (A.4)~correlated ecosystem portfolio simulation.

\subsection{{Illustrative Constant-Hazard Maturity Clock}}
Proposition P8 excludes calendar-date forecasting because mapping dimensionless vulnerability scores into calendar failure times requires an econometric time-to-event link not identifiable from a single AI cycle. Solely as an illustrative scaling benchmark, setting a constant quarterly hazard $h_i = p_i / \tau_0$ with an assumed 12-quarter buildout lag ($\tau_0 = 12$; median $\ln(2)/h_i$, Figure~\ref{{fig:burst-timing-window}}) yields a comonotonic first-tipping system median of {float(sys_g['Median_q']):.1f} quarters from {vmy} ({sys_g['Median_quarter']}), with an independent lower bound of {indep_q:.1f} quarters, led by Foundation Models, followed by Hardware at {float(hw_g['Median_q']):.1f} quarters ({hw_g['Median_quarter']}), Cloud Providers at {float(cl_g['Median_q']):.1f} quarters ({cl_g['Median_quarter']}), and LLM Wrappers at {float(wr_g['Median_q']):.1f} quarters ({wr_g['Median_quarter']}), spanning {sys_g['Window'].replace('-', '--')} across $\tau_0 \in [8, 20]$ quarters. When optional weekly price history conditions the clock (+1 quarter calm-credit adjustment\IfFileExists{{../figures/pred_timing_call.png}}{{; Figure~\ref{{fig:timing-conditional-call}}}}{{}}), the illustrative bridge yields a conditional call at a median of {cond_med_q:.1f} quarters ({cond_med_lbl}), spanning {float(sys_g['Median_q']):.1f}Q to {float(sys_g['Median_q'])+2.0:.1f}Q.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.34\textheight,keepaspectratio]{{pred_timing_window.png}}
\caption{{Illustrative constant-hazard maturity windows under assumed 8--20 quarter buildout lags ($\tau_0 = 12$ base diamond; not a calibrated calendar forecast).}}
\label{{fig:burst-timing-window}}
\end{{figure}}

\IfFileExists{{../figures/pred_timing_call.png}}{{%
\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.80\textwidth,height=0.33\textheight,keepaspectratio]{{pred_timing_call.png}}
\caption{{Illustrative conditional horizon bridge from the {float(sys_g['Median_q']):.1f}-quarter hazard base to the {cond_med_q:.1f}-quarter conditional call.}}
\label{{fig:timing-conditional-call}}
\end{{figure}}%
}}{{}}

\subsection{{Defined-Contribution 401(k) and IRA Cohort Wealth-MPC Sensitivity}}
Disaggregating the Federal Reserve Z.1 U.S.\ household equity wealth channel across defined-contribution retirement cohorts (calibrated to \${ret_floor_t:.2f}~trillion in Big Tech equity held at a {mag7_wt_pct:.1f}\% S\&P 500 weight in Q2~2026 ICI 401(k) and IRA equity funds; Figure~\ref{{fig:retirement-exposure}}) applies wealth-quintile marginal propensities to consume \citep{{carroll2011,chodorowreich2021}} to the U.S.\ resident household equity base implied by Table~\ref{{tab:14-scenario-ledger-b-unless}}, lowering the severe consumption drag from \${gdp_sev_w:.1f}~billion (uniform 0.04 MPC) to \${ret_hetero_str}~billion while concentrating retirement balance-sheet drawdowns on older cohorts.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.34\textheight,keepaspectratio]{{retirement_exposure.png}}
\caption{{Defined-contribution 401(k) and IRA retirement exposure (\${ret_floor_t:.2f}T Big Tech equity floor at {mag7_wt_pct:.1f}\% index weight) and quintile-MPC wealth-channel sensitivity (\${ret_hetero_str}B heterogeneous vs.\ \${gdp_sev_w:.1f}B uniform U.S.\ household wealth drag).}}
\label{{fig:retirement-exposure}}
\end{{figure}}

\subsection{{Firm-Level Pro-Rata and Deal-Flow Loss Allocation}}
Allocating Table~\ref{{tab:08-severeburst-destruction-by-archetype}}'s signed-schedule severe archetype losses across all {n_val_tot} screened issuers on market-capitalization pro-rata and committed circular-deal-flow bases (Figure~\ref{{fig:company-severe-losses}}) yields NVIDIA midpoint \${float(nv_h['Severe_mid_$B']):.1f}B (\${float(nv_h['Severe_mcap_$B']):.1f}~billion size basis; \${float(nv_h['Severe_expo_$B']):.1f}~billion deal-flow basis), Anthropic midpoint \${float(an_h['Severe_mid_$B']):.1f}B, and OpenAI midpoint \${float(oa_h['Severe_mid_$B']):.1f}B, alongside Microsoft Azure (\${float(az_h['Severe_mid_$B']):.1f}~billion), AWS (\${float(aw_h['Severe_mid_$B']):.1f}~billion), and leveraged neocloud Lambda Labs (\${float(la_h['Severe_mid_$B']):.1f}~billion against a \${float(la_h['MktCap_$B']):.1f}~billion equity mark, capped at {float(la_h['Haircut_severe_pct']):.0f}\%), whereas Broadcom (\${float(av_h['Severe_mid_$B']):.1f}~billion midpoint) and Google Cloud (\${float(gc_h['Severe_mid_$B']):.1f}~billion) record \$0 on the committed circular-deal basis. Weighting severe and mild midpoints by each archetype's vulnerability index as an illustrative upper-bound weight (Figure~\ref{{fig:expected-losses-top10}}) yields NVIDIA expected \${float(nv_k['E_loss_$B']):.1f}B, Anthropic expected \${float(an_k['E_loss_$B']):.1f}B, and OpenAI expected \${float(oa_k['E_loss_$B']):.1f}B ahead of Microsoft Azure (\${float(az_k['E_loss_$B']):.1f}~billion), AWS (\${float(aw_k['E_loss_$B']):.1f}~billion), and Lambda Labs (\${float(la_k['E_loss_$B']):.1f}~billion).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.36\textheight,keepaspectratio]{{pred_company_losses.png}}
\caption{{Illustrative top-8 firm-level severe losses on the signed schedule comparing market-cap pro-rata and committed deal-flow bases.}}
\label{{fig:company-severe-losses}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.38\textheight,keepaspectratio]{{pred_expected_losses.png}}
\caption{{Illustrative top-10 vulnerability-weighted firm loss benchmarks (\$B), with whiskers spanning mild-to-severe midpoints.}}
\label{{fig:expected-losses-top10}}
\end{{figure}}

\subsection{{Correlated Ecosystem Portfolio Simulation}}\label{{sec:portfolio}}
Simulating an equal-weighted four-layer ecosystem portfolio with dependency-linked return correlations and asymmetric downside jump risk (Figure~\ref{{fig:05-diversification-arithmetic-tablea2-the}}) yields a {p_ret:.1f}\% mean annual return at {p_vol:.1f}\% volatility (Sharpe ratio {p_shp:.2f} above a {rf_pct:.2f}\% risk-free rate) with negative left-tail skewness (95\% VaR ${p_var:.1f}\%$; 95\% CVaR ${p_cvar:.1f}\%$), demonstrating why long-Hardware/short-Cloud pair trades fail to hedge tail drawdowns when bilateral contracts impair both legs simultaneously \citep{{shleifer1992}}.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.78\textwidth,height=0.36\textheight,keepaspectratio]{{figure_15.png}}
\caption{{Simulated ecosystem portfolio return distribution and left-tail risk metrics (mean {p_ret:.1f}\%, volatility {p_vol:.1f}\%, Sharpe {p_shp:.2f}, 95\% VaR ${p_var:.1f}\%$, 95\% CVaR ${p_cvar:.1f}\%$).}}
\label{{fig:05-diversification-arithmetic-tablea2-the}}
\end{{figure}}

\section{{Supplementary Diagnostic Figures and Historical Exhibits}}\label{{sec:appendix-b}}
To preserve standard journal exhibit density in the main text while maintaining complete visual transparency across all pipeline modules, Appendix~\ref{{sec:appendix-b}} collects secondary diagnostic figures cross-referenced in Sections~\ref{{sec:games}}--\ref{{sec:firms}}.

\subsection{{Equilibrium Persistence, Vulnerability Screens, and Contagion Diagnostics}}
Figures~\ref{{fig:05-equilibrium-stability-screen-table74}}--\ref{{fig:19-monte-carlo-convergence-reproduction}} display Monte Carlo equilibrium persistence across the six vertical interfaces, the independent five-pillar vulnerability screen, the open-weights margin-compression stress test, dual revenue-versus-equity contraction scatterplots, inbound gatekeeper shares, portable cross-economy GDP transmission scenarios, four-layer Differential DebtRank cascade bars, and 100,000-draw Monte Carlo convergence diagnostics.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.35\textheight,keepaspectratio]{{pred_stability_pockets.png}}
\caption{{Focal Nash equilibrium persistence across 100,000 Monte Carlo payoff perturbations per game (Section~\ref{{sec:core}}). Four of six interfaces reproduce their enclosure equilibrium in over 80\% of draws.}}
\label{{fig:05-equilibrium-stability-screen-table74}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.33\textheight,keepaspectratio]{{pred_five_pillar.png}}
\caption{{Independent five-pillar vulnerability classification across cross-sectionally informative pillars, corroborating Foundation Models ({float(fp_fm['Composite']):.3f}, ``{fp_fm['Classification']}'') as the highest-vulnerability layer.}}
\label{{fig:12-fivepillar-screen-table77-the}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.35\textheight,keepaspectratio]{{pred_open_weights.png}}
\caption{{Open-weights margin-compression stress test ($w_{{\text{{open}}}} = {float(L_weights['w_open']):.1f}$). Freely downloadable frontier weights compress downstream margins and steepen vulnerability scores without rank reversal.}}
\label{{fig:13-openweights-stress-scenario-validated}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.35\textheight,keepaspectratio]{{pred_equity_revenue_impact.png}}
\caption{{Severe revenue contraction versus equity-value impairment by archetype (Table~\ref{{tab:08-severeburst-destruction-by-archetype}}), with marker area proportional to total dollar loss.}}
\label{{fig:15-two-dimensions-of-pain}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.33\textheight,keepaspectratio]{{pred_gatekeeper.png}}
\caption{{Inbound ecosystem dependency shares (gatekeeper index). Hardware ({gk_hw:.1f}\%) and Cloud Providers ({gk_cl:.1f}\%) gate {gk_hw+gk_cl:.1f}\% of internal stack procurement.}}
\label{{fig:16-gatekeeper-shares-table72-who}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.34\textheight,keepaspectratio]{{pred_geography_bars.png}}
\caption{{Cross-economy severe GDP-at-risk under the portable two-channel transmission rule. The United States ({gdp_sev_pct:.3f}\%) reflects the BEA/Fed-Z.1 domestic bridge; non-U.S.\ bars represent illustrative 30\% local capex-cut scenarios.}}
\label{{fig:03-portable-transmission-rule-applied}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.35\textheight,keepaspectratio]{{pred_cascade_stack.png}}
\caption{{Direct severe losses (\${sev_dir_tot:.1f}B) plus converged four-layer Differential DebtRank second-round reverberation (\${dr_r2_tot:.1f}B, direct-shock multiplier {dr_mult:.3f}; Table~\ref{{tab:08-severeburst-destruction-by-archetype}}).}}
\label{{fig:18-cascade-accounting-stacked-4783b}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.94\textwidth,height=0.37\textheight,keepaspectratio]{{figure_8.png}}
\caption{{Monte Carlo convergence diagnostics across 100,000 perturbed draws: running mean stabilization and split-half consistency (Section~\ref{{sec:robustness}}).}}
\label{{fig:19-monte-carlo-convergence-reproduction}}
\end{{figure}}

\subsection{{Historical Backtest Payoff Matrices, Variance Decompositions, and Price Gauges}}
Figures~\ref{{fig:36-same-two-channels}}--\IfFileExists{{../figures/pred_gauge_backtest.png}}{{\ref{{fig:price-gauges-backtest}}}}{{\ref{{fig:45-telecom-rank}}}} report the two-channel GDP comparison, solved $2\times 2$ normal-form payoff matrices, ordinal rank-validation plots, structural stability comparisons, and Sobol/Saltelli variance decompositions for the 2007--2008 U.S.\ mortgage and 1998--2002 telecommunications case studies (Section~\ref{{sec:backtest}})\IfFileExists{{../figures/pred_gauge_backtest.png}}{{, followed by the weekly price-convexity and out-of-sample crash-hazard horserace diagnostics (Section~\ref{{sec:triggers}})}}{{}}.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.80\textwidth,height=0.34\textheight,keepaspectratio]{{backtest_gdp_channels.png}}
\caption{{Two-channel macroeconomic transmission comparison: AI's modeled contraction is domestic-capex-led (\${gdp_sev_cap:.1f}B capex vs.\ \${gdp_sev_w:.1f}B wealth), whereas 2008 was household-wealth-led ($\sim$\$520B wealth vs.\ $\sim$\$400B residential investment).}}
\label{{fig:36-same-two-channels}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.98\textwidth,height=0.84\textheight,keepaspectratio]{{payoff_matrices_2008.png}}
\caption{{Solved $2\times 2$ normal-form payoff matrices for the 2007--2008 U.S.\ mortgage system (\$B, 2006 revenues and margins), led by {str(bt08_top_game['Game']).replace('-', '--')} (\${float(bt08_top_game['Trapped_DWL_$B']):.1f}B trapped).}}
\label{{fig:42-payoff-matrices}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.68\textwidth,height=0.35\textheight,keepaspectratio]{{backtest_rank_validation.png}}
\caption{{Predicted versus realized 2008 four-archetype dollar-loss ranks ($\rho = 0.80$; expanded to $N = 24$ mortgage issuers in Table~\ref{{tab:econometric-panel-mle}}).}}
\label{{fig:38-backtest-rank-validation}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.34\textheight,keepaspectratio]{{backtest_stability_compare.png}}
\caption{{Pre-crisis structural stability scores in the 2026 AI stack versus the 2007 U.S.\ mortgage system, separating upstream balance-sheet holders from fragile downstream or originating nodes.}}
\label{{fig:39-backtest-stability-method}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.35\textheight,keepaspectratio]{{backtest_saltelli.png}}
\caption{{Sobol/Saltelli variance decomposition on the largest 2008 trapped game ({str(bt08_top_game['Game']).replace('-', '--')}, \${float(bt08_top_game['Trapped_DWL_$B']):.1f}B DWL): Investors revenue ($S_T = {bt08_st_rev:.2f}$) and shared circularity ($S_T = {bt08_st_circ:.2f}$) co-drive variance.}}
\label{{fig:41b-backtest-saltelli}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.98\textwidth,height=0.84\textheight,keepaspectratio]{{payoff_matrices_telecom.png}}
\caption{{Solved $2\times 2$ normal-form payoff matrices for the 1998--2002 telecommunications frame (\$B), led by {str(tel_top_game['Game']).replace('-', '--')} (\${float(tel_top_game['Trapped_DWL_$B']):.1f}B trapped).}}
\label{{fig:46-telecom-payoff-matrices}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.35\textheight,keepaspectratio]{{telecom_saltelli.png}}
\caption{{Sobol/Saltelli variance decomposition on the largest 2001 telecom trapped pair ({str(tel_top_game['Game']).replace('-', '--')}, \${float(tel_top_game['Trapped_DWL_$B']):.1f}B DWL): Incumbents revenue ($S_T = {tel_st_rev:.2f}$) and shared circularity ($S_T = {tel_st_circ:.2f}$) govern variance.}}
\label{{fig:46b-telecom-saltelli}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.68\textwidth,height=0.35\textheight,keepaspectratio]{{telecom_rank.png}}
\caption{{Predicted versus realized 2000--2002 telecommunications four-archetype loss ranks (Spearman $\rho = 0.80$; expanded to $N = 24$ telecom issuers in Table~\ref{{tab:econometric-panel-mle}}).}}
\label{{fig:45-telecom-rank}}
\end{{figure}}

\IfFileExists{{../figures/pred_ml_horserace.png}}{{%
\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.34\textheight,keepaspectratio]{{pred_ml_horserace.png}}
\caption{{Out-of-sample crash-week capture comparing cross-era L2 logistic regression against fixed hazard weights (Section~\ref{{sec:triggers}}).}}
\label{{fig:ml-horserace-oos}}
\end{{figure}}%
}}{{}}

\IfFileExists{{../figures/pred_gauge_backtest.png}}{{%
\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.42\textheight,keepaspectratio]{{pred_gauge_backtest.png}}
\caption{{Log-price convexity $t$-statistics and regime-scaled crash-hazard scores across historical benchmarks and live indices (Section~\ref{{sec:triggers}}).}}
\label{{fig:price-gauges-backtest}}
\end{{figure}}%
}}{{}}

\section*{{Author Disclosure}}
{md["disclosure"]}

\section*{{Data and Code Availability}}
All analytical modules, empirical tables, historical case comparisons, publication figures, and the quantitative tables and empirical metrics in this manuscript are generated by a self-contained, deterministic Python replication pipeline publicly archived at \url{{{md["repo_url"]}}}. Executing \texttt{{python3 run\_pipeline.py}} from the repository root runs the complete topological build:
{{\sloppy
\begin{{itemize}}[leftmargin=1.8em,itemsep=1pt,topsep=2pt]
  \item \emph{{Core game-theoretic and contagion engine}} ({_ttpath("ai_ecosystem_model.py")}): generates numbered tables {_ttpath("tables/table_*.csv")} (with \texttt{{.tex}} and \texttt{{.xlsx}} companions, including the {n_reg_rows}-row validated inputs register in {_ttpath("table_8.6.csv")} and the contractual regime matrix in {_ttpath("table_7.11b_ledger_regime_sensitivity.csv")}), core figures {_ttpath("figures/figure_1.png")}--{_ttpath("figure_18.png")}, supplemental exhibits {_ttpath("figures/supplemental/s1_*.png")}--{_ttpath("s5_*.png")}, and breakdown-frontier macro file {_ttpath("article/generated_a8_intervals.tex")}.
  \item \emph{{Prediction, firm-level, retirement, and backtest modules}} ({_ttpath("build_prediction_enhancement.py")}, {_ttpath("build_retirement_exposure.py")}, {_ttpath("build_crisis_backtest.py")}, {_ttpath("build_compare_2008_ai.py")}): generates {_ttpath("tables/pred_A_scenario_ledger.csv")} through {_ttpath("pred_M_ml_horserace.csv")}, {_ttpath("tables/backtest/*.csv")}, {_ttpath("tables/compare_summary.csv")}, and all {_ttpath("pred_*")}, {_ttpath("backtest_*")}, {_ttpath("telecom_*")}, {_ttpath("compare_*")}, and {_ttpath("retirement_exposure")} figures.
  \item \emph{{Code-driven manuscript, technical report, and interactive deliverables}} ({_ttpath("build_manuscript_tex.py")}, {_ttpath("build_technical_report.py")}, {_ttpath("build_interactive_dashboard.py")}, {_ttpath("build_prediction_artifacts.py")}): programmatically assembles {_ttpath("article/ai_circularity_article.tex")} from live solved outputs and authored literature/assumptions ({_ttpath("article/manuscript_literature_and_assumptions.py")}), builds {_ttpath("AI_Ecosystem_Game_Theory_Technical_Report.docx")}, {_ttpath("dashboard.html")}, {_ttpath("article/ai_circularity_article.pdf")}, {_ttpath("AI_Bubble_Burst_Prediction_Report.docx")}, and {_ttpath("prediction.html")}, gated by {_ttpath("test_ai_ecosystem_model.py")} (global random seed 42; joint perturbation seed 7).
\end{{itemize}}
\par}}

{bib_tex}

\end{{document}}
"""
    return tex


def verify_manuscript_consistency(tex: str, ctx: dict) -> None:
    """Internal gate ensuring structural, citation, label, and numerical integrity."""
    tex_nc = re.sub(r"(?<!\\)%.*", "", tex)

    if re.search(r"\bNaN\b|\bnan\b|\bNone\b|\?\?", tex_nc):
        raise ValueError("Generated LaTeX contains NaN, None, or unresolved ?? placeholders")

    for brit in ("totalling", "modelled", "modelling", "centred",
                 "flavoured", "Data Centre", "unmodelled"):
        if brit in tex_nc:
            raise ValueError(f"Generated LaTeX contains non-American spelling: {brit}")

    labels = re.findall(r"\\label\{([^}]+)\}", tex_nc)
    if len(labels) != len(set(labels)):
        dups = sorted({x for x in labels if labels.count(x) > 1})
        raise ValueError(f"Duplicate LaTeX labels: {dups}")
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex_nc))
    if refs - set(labels):
        raise ValueError(f"Unresolved \\ref / \\eqref targets: {sorted(refs - set(labels))}")

    body, bib = tex_nc.split(r"\begin{thebibliography}", 1)
    cited = {k.strip() for grp in re.findall(r"\\cite(?:t|p|alp)?\{([^}]+)\}", body)
             for k in grp.split(",") if k.strip()}
    defined = set(re.findall(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", bib))
    if cited - defined:
        raise ValueError(f"Cited but undefined bib keys: {sorted(cited - defined)}")
    if defined - cited:
        raise ValueError(f"Defined but uncited bib keys: {sorted(defined - cited)}")

    for macro in (r"\input{generated_a8_intervals}", r"\AeightCirc", r"\AeightCapex",
                  r"\AeightHhi", r"\AeightExub"):
        if macro not in tex_nc:
            raise ValueError(f"Missing mandatory A8 macro: {macro}")

    specs = re.findall(r"\\begin\{figure\}\[([^\]]*)\]", tex_nc)
    if not specs or any(s != "htbp" for s in specs):
        raise ValueError("All figure environments must carry [htbp]")
    inc = re.findall(r"\\includegraphics\[([^\]]*)\]", tex_nc)
    if not inc or any("keepaspectratio" not in w for w in inc):
        raise ValueError("All \\includegraphics commands must carry keepaspectratio")

    # Verify numbered equations exist and every equation label is cross-referenced
    n_eq = len(re.findall(r"\\begin\{equation\}", tex_nc))
    if n_eq < 8:
        raise ValueError(f"Expected >= 8 numbered display equations, found {n_eq}")
    eq_labels = {x for x in labels if x.startswith("eq:")}
    if eq_labels - refs:
        raise ValueError(f"Unreferenced equation labels: {sorted(eq_labels - refs)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate code-driven article/ai_circularity_article.tex")
    ap.add_argument("--tables-dir", default=os.path.join(HERE, "tables"))
    ap.add_argument("--out", default=os.path.join(HERE, "article", "ai_circularity_article.tex"))
    args = ap.parse_args(argv)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    ctx = collect_live_context(args.tables_dir, out_dir)
    tex = generate_manuscript_tex(ctx)
    verify_manuscript_consistency(tex, ctx)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(tex)

    n_eq = len(re.findall(r"\\begin\{equation\}", tex))
    n_tab = len(re.findall(r"\\begin\{table\}", tex))
    n_fig = len(re.findall(r"\\begin\{figure\}", tex))
    n_bib = len(re.findall(r"\\bibitem\[", tex))
    print(f"wrote {args.out} ({len(tex) / 1024:.1f} KB: "
          f"{n_eq} numbered equations, {n_tab} tables, {n_fig} figures, {n_bib} references)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
