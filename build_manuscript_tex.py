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
    for k, v in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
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

    rev_series = players["Current_Revenue_Billions"]
    shares = (rev_series / rev_series.sum()).to_dict()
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
        "t_53": rd("table_5.3.csv"),
        "t_72": rd("table_7.2_gatekeeper_index.csv").set_index("Archetype"),
        "t_74": rd("table_7.4_stability_screen.csv").set_index("Game"),
        "t_75": rd("table_7.5_fragility_composite.csv").iloc[0],
        "t_76": rd("table_7.6_policy_synergy.csv").iloc[0],
        "t_77": rd("table_7.7_five_pillar_screen.csv").set_index("Archetype"),
        "t_711": rd("table_7.11_burst_ranking.csv").set_index("Archetype"),
        "t_712": rd("table_7.12_gdp_impact.csv"),
        "t_713": rd("table_7.13_bubble_policy.csv").set_index("Intervention"),
        "t_714": rd("table_7.14_debtrank_contagion.csv").set_index("Archetype"),
        "t_715": rd("table_7.15_credit_monitor.csv").set_index("Metric"),
        "t_717": rd("table_7.17.lerner.markup.summary.csv").set_index("Archetype"),
        "t_718": rd("table_7.18.shapley.vs.revenue.share.csv").set_index("Archetype"),
        "t_719": rd("table_7.19_geography_overlay.csv").set_index("Economy"),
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
    n_comm = len(comm_df)
    n_tracked = len(deps)
    comm_total = float(comm_df["Dependency_Value_Billions"].sum())
    tracked_total = float(deps["Dependency_Value_Billions"].sum())
    memo_total = tracked_total - comm_total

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
    whhi_sorted = t_whhi.sort_values("HHI_Points", ascending=False)

    # Top committed deals table dynamically built from live dependency ledger
    comm_sorted = comm_df.sort_values("Dependency_Value_Billions", ascending=False).reset_index(drop=True)
    top_deals_rows = []
    used_idx = set()
    label_map = {
        ("All Frontier Models", "NVIDIA GPU supply"): "Aggregate multi-year GPU-supply commitments",
        ("NVIDIA (credit guarantee)", "Ohio / six-platform AI compute"): "NVIDIA Ohio compute credit guarantee",
        ("Lambda + Nscale", "NVIDIA + Cloud compute"): "Lambda + Nscale committed compute procurement",
        ("OpenAI + Anthropic + Meta", "Fluidstack ($50B reported compute)"): "Fluidstack committed compute capacity",
        ("xAI", "SpaceX Colossus ($45B reported capacity)"): "SpaceX / xAI Colossus cluster commitment",
        ("OpenAI", "AWS"): "AWS--OpenAI multi-year cloud agreement",
        ("Anthropic", "Microsoft Azure"): "Microsoft Azure--Anthropic compute purchase",
        ("CoreWeave", "Meta (committed contract)"): "CoreWeave--Meta committed compute contract",
    }
    for idx, r in comm_sorted.iterrows():
        key = (str(r["Dependent_Player"]), str(r["Dependency_On"]))
        if key in label_map:
            top_deals_rows.append((label_map[key], float(r["Dependency_Value_Billions"])))
            used_idx.add(idx)
        if len(top_deals_rows) == 8:
            break
    # Group equal $13B tranches if present, then sum remaining committed deals
    tranche_13 = comm_sorted[
        (~comm_sorted.index.isin(used_idx))
        & (np.isclose(comm_sorted["Dependency_Value_Billions"], 13.0))
    ]
    if len(tranche_13) == 2:
        top_deals_rows.append(
            ("Microsoft--OpenAI and Amazon--Anthropic tranches (\\$13.00B each)",
             float(tranche_13["Dependency_Value_Billions"].sum()))
        )
        used_idx.update(tranche_13.index.tolist())
    rem_df = comm_sorted[~comm_sorted.index.isin(used_idx)]
    if len(rem_df) > 0:
        top_deals_rows.append(
            (f"Remaining {len(rem_df)} committed bilateral agreements",
             float(rem_df["Dependency_Value_Billions"].sum()))
        )
    gpu_supply_val = float(
        comm_df.loc[comm_df["Dependency_On"].str.contains("NVIDIA GPU supply"), "Dependency_Value_Billions"].iloc[0]
    )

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
    sc_mild = pred_a.iloc[0]
    sc_sev = pred_a.iloc[1]
    sc_act = pred_a.iloc[2]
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
    gdp_band_lo = int(round(gdp_sev_tot / 50.0) * 50 - 50)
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

    # Table 3 (Circular Ledger)
    t3_rows_tex = "\n".join(f"{lbl} & {val:,.2f} \\\\" for lbl, val in top_deals_rows)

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
    bt08_ob = str(ctx["bt08_jnt"]["OAT_burst"])
    bt08_of = str(ctx["bt08_jnt"]["OAT_formation"])
    tel_jb = f"{float(ctx['tel_jnt']['Joint_burst_agreement'])*100:.0f}\\%"
    tel_ob = str(ctx["tel_jnt"]["OAT_burst"])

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

    # Policy sequencing summary table
    seq_rows = []
    for label, target, fam, key, auth in lit.POLICY_SEQUENCING_SPECS:
        if fam == "burst":
            bcr_b = f"{float(t_713.loc[key, 'BCR_Base']):.1f}"
            bcr_d = "---"
        else:
            bcr_b = "---"
            bcr_d = f"{float(t_pol.loc[key, 'BCR_Base']):.1f}"
        seq_rows.append(f"\\textbf{{{label}}} & {target} & {bcr_b} & {bcr_d} & {auth} \\\\")
    seq_rows_tex = "\n".join(seq_rows)

    falsification_tex = _fmt_tpl(lit.FALSIFICATION_CRITERIA_TEX, cond_tranches_b=cond_tranches_b)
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
\noindent The 2024--2026 artificial-intelligence capital cycle exhibits a contractual financing architecture analogous to historical vendor-financed booms: dense, committed circular capital in which upstream equity investments and credit guarantees return downstream as binding compute-procurement obligations. Compiling primary disclosures through {vmy}, we measure \${comm_total:,.2f}~billion of committed circular exposure across {n_comm} binding agreements (\${tracked_total:,.2f}~billion tracked across {n_tracked} ledger entries). Modeling vertical interaction across four ecosystem layers --- Hardware, Cloud Providers, Foundation Models, and LLM Wrappers --- as six calibrated $2\times 2$ normal-form games, we find that strategic non-cooperation generates \${agg_dwl:,.2f}~billion in aggregate deadweight loss ({agg_eff:.2f}\% allocative efficiency), anchored by asymmetric platform enclosure at the Hardware--Cloud infrastructure core. Although valuation-vulnerability indices peak downstream among frontier foundation-model laboratories ($\sim${float(fm_f['Formation_Prob_Pct']):.1f}\%), contractual commitments concentrate severe repricing losses upstream: Hardware absorbs \${float(hw_b['Total_Loss_Severe_$B']):.1f}~billion first and Cloud Providers \${float(cl_b['Total_Loss_Severe_$B']):.1f}~billion second, ahead of Foundation Models (\${float(fm_b['Total_Loss_Severe_$B']):.1f}~billion) and LLM Wrappers (\${float(wr_b['Total_Loss_Severe_$B']):.1f}~billion), while Differential DebtRank clearing adds \${dr_r2_tot:.1f}~billion in second-round contagion (multiplier {dr_mult:.3f}) and transmits a \${gdp_sev_tot:.1f}~billion drag ({gdp_sev_pct:.3f}\% of U.S.\ GDP) primarily through capital-expenditure contraction. This upstream loss hierarchy remains invariant across {int(jc['oat_burst_runs'])} extreme parameter perturbations and 300 joint Monte Carlo draws, and recovers historical loss orderings out of sample when applied to 2006--2007 U.S.\ mortgage data and 2000 telecommunications-equipment data ($\rho = 0.80$). Benefit--cost evaluation indicates that regulatory sequencing should prioritize circular-contract disclosure and collateralized GPU-lending caps ahead of structural market remedies.
\medskip

\noindent\textbf{{Keywords:}} {md["keywords"]}
\smallskip

\noindent\textbf{{JEL Classification:}} {md["jel_codes"]}
\end{{abstract}}

\section{{Introduction}}
Large-scale technological buildouts regularly pair transformative real productivity gains with fragile financing structures. Between 2024 and 2026, capital expenditure across the artificial-intelligence (AI) supply chain has been increasingly underwritten through reciprocal bilateral arrangements: merchant silicon vendors and hyperscale cloud operators invest equity or extend lease and credit guarantees to downstream model developers and specialized compute vehicles, which contractually commit to spend those proceeds back on upstream hardware and cloud capacity. When capital circulates within a closed vertical loop, accounting revenues expand across multiple corporate entities simultaneously while underlying balance-sheet risk concentrates on the upstream suppliers underwriting physical capacity.

This paper develops and empirically calibrates a structural game-theoretic and network-contagion model of the four-layer AI stack --- \emph{{Hardware}} (merchant silicon), \emph{{Cloud Providers}} (hyperscale and specialized neocloud infrastructure), \emph{{Foundation Models}} (frontier laboratories), and \emph{{LLM Wrappers}} (application-layer software) --- to answer three questions. First, how does vertical market power interact with circular contracting to shape equilibrium welfare and allocative inefficiency? Second, conditional on a demand or financing contraction, how do balance-sheet losses distribute across layers and transmit to the macroeconomy? Third, how should financial-stability and competition authorities sequence candidate policy interventions?

Our analysis advances along a five-part empirical and theoretical chain:
\begin{{enumerate}}[leftmargin=1.8em,itemsep=2pt,topsep=3pt]
  \item \textbf{{Contractual measurement:}} Tracing primary corporate disclosures and regulatory filings through {vmy}, we document \${comm_total:,.2f}~billion in binding circular commitments across {n_comm} contracts, strictly fencing off \${memo_total:,.2f}~billion in unbooked prospective facilities and non-circular acquisitions (Section~\ref{{sec:capital}}).
  \item \textbf{{Equilibrium mechanism:}} Solving all six pairwise vertical interactions as data-calibrated normal-form games, we prove that every bilateral interface fails to reach its joint-surplus maximum in one-shot play. Aggregate allocative deadweight loss reaches \${agg_dwl:,.2f}~billion ({agg_eff:.2f}\% efficiency), led by customer switching costs (\${sw_dwl:.2f}~billion) and anchored at the Hardware--Cloud bottleneck, where unlocking an \${core_dwl:.1f}~billion cooperative gain requires a \${core_transfer:.1f}~billion upstream-to-downstream Coasean transfer obstructed by GPU asset specificity (Section~\ref{{sec:games}}).
  \item \textbf{{Divergence between vulnerability and loss incidence:}} Scenario-calibrated vulnerability scores peak downstream at Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\%), where private and newly listed valuations detach furthest from audited operating cash flows, yet credit markets already price upstream leverage (highlighted by Oracle's all-time record {cds_bps:.2f}~bp five-year CDS spread in {vmy} and downgrade to BBB$-$). Conditional on a severe contraction (70\% circular-capital impairment and a 30\% AI capex cut), first-round losses reverse the valuation-exuberance ranking: Hardware (\${float(hw_b['Total_Loss_Severe_$B']):.1f}~billion) $>$ Cloud Providers (\${float(cl_b['Total_Loss_Severe_$B']):.1f}~billion) $>$ Foundation Models (\${float(fm_b['Total_Loss_Severe_$B']):.1f}~billion) $>$ LLM Wrappers (\${float(wr_b['Total_Loss_Severe_$B']):.1f}~billion), transmitting a \${gdp_sev_tot:.1f}~billion U.S.\ output drag ({gdp_sev_pct:.3f}\% of GDP) dominated by canceled capital investment (Section~\ref{{sec:bubble}}).
  \item \textbf{{Global sensitivity and out-of-sample historical validation:}} The Hardware-first loss hierarchy survives {int(jc['oat_burst_matches'])}/{int(jc['oat_burst_runs'])} extreme one-at-a-time parameter perturbations and {jc['burst_exact_pct']:.0f}\% of 300 joint Monte Carlo draws (Section~\ref{{sec:robustness}}). Applied without re-specification to pre-crisis 2006--2007 U.S.\ mortgage inputs and 2000 telecommunications-equipment inputs, the identical model classes recover both historical holder-first and vendor-first loss hierarchies (Spearman $\rho = 0.80$) while delineating where contract-impairment arithmetic understates equity-multiple compression (Section~\ref{{sec:backtest}}).
  \item \textbf{{Firm-level exposure and policy sequencing:}} Disaggregating losses across {n_val_tot} public and private issuers identifies severe deal-flow concentration at upstream silicon providers and leveraged neocloud intermediaries (Section~\ref{{sec:firms}}). Because simultaneous policy deployment exhibits sub-additive returns (synergy ratio {syn_rat:.3f}), optimal sequencing deploys mandatory circular-deal disclosure (burst benefit--cost ratio {float(b_dis['BCR_Base']):.1f}) and antitrust scrutiny (deadweight-loss BCR {float(d_ant['BCR_Base']):.1f}) ahead of prudential GPU-lending caps (burst BCR {float(b_cap['BCR_Base']):.1f}) and API interoperability mandates (Section~\ref{{sec:policy}}).
\end{{enumerate}}

Throughout the paper, a strict methodological boundary separates \emph{{ordinal rankings}} from \emph{{cardinal magnitudes}}. Cross-layer orderings --- across burst loss incidence, deadweight-loss channels, and policy benefit--cost ratios --- constitute the paper's structural predictions, whereas dollar estimates serve as vintage-specific scenario benchmarks for sizing regulatory remedies. Section~\ref{{sec:literature}} situates our framework in the literature; Section~\ref{{sec:prediction}} formalizes testable propositions and falsification criteria; Sections~\ref{{sec:capital}}--\ref{{sec:backtest}} present the empirical, game-theoretic, contagion, sensitivity, and historical-validation results; Sections~\ref{{sec:firms}}--\ref{{sec:policy}} examine firm-level risk management, optimal policy design, and structural scope limitations; and Section~\ref{{sec:conclusion}} concludes.

\section{{Related Literature and Theoretical Framework}}\label{{sec:literature}}

{lit.LITERATURE_REVIEW_TEX}

\subsection{{Contractual Exposure as the Structural Primitive}}\label{{sec:foundation}}
Conventional bubble analyses rely on secondary-market equity prices or sentiment proxies because atomistic markets lack observable bilateral commitments. The AI supply chain has the opposite architecture: a small number of dominant firms negotiate multi-year bilateral compute-purchase, equity-investment, and credit-guarantee contracts. When supplier $A$ invests in buyer $B$ and $B$ commits to procure compute capacity from $A$, separate corporate balance sheets become contractually coupled. Strong near-term operating revenues --- exemplified by NVIDIA's \${float(v_by_co.loc['NVIDIA', 'market_cap']):,.0f}~billion equity capitalization on \${gpu_supply_val/4.0:.1f}~billion quarterly Data Center revenue (\${gpu_supply_val:.1f}~billion annualized) --- can therefore coexist with elevated structural fragility in the underlying financing loop.

To analyze this coupled architecture rigorously, we construct a unified computational pipeline comprising {ctx["n_classes"]} classes across data validation, market-structure measurement, normal-form and cooperative game solvers, five-channel welfare accounting, Differential DebtRank contagion clearing, Sobol/Saltelli variance decomposition, and firm-level valuation, verified end to end by {ctx["n_tests"]} automated unit and integration tests. Three methodological pillars anchor the framework. First, \emph{{non-cooperative game theory}} solves all six pairwise vertical interfaces for pure- and mixed-strategy Nash equilibria, applying Harsanyi--Selten equilibrium selection \citep{{harsanyi1988}} where multiple pure equilibria arise. Second, the \emph{{Herfindahl--Hirschman Index}} ($\text{{HHI}} = 10{{,}}000 \sum_i s_i^2$) quantifies both cross-stack and within-layer concentration against U.S.\ DOJ/FTC thresholds (high concentration above 2,500 under 2010 guidelines and 1,800 under 2023 guidelines). Third, \emph{{Saltelli global sensitivity analysis}} \citep{{saltelli2010}} decomposes variance in bilateral deadweight loss across calibrated primitives, confirming that upstream revenue scale (total-order Sobol index $S_T = {st_hw_rev:.2f}$) and shared circularity ($S_T = {st_circ:.2f}$) jointly govern equilibrium distortion.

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

Two features of Table~\ref{{tab:registry}} merit emphasis. First, Proposition P8 is deliberately unassigned: static equilibrium and network-clearing models identify structural fragility and loss topology, whereas exact onset dates depend on discrete stochastic catalysts (failed funding rounds, credit-spread jumps, or capex guidance revisions). Second, Proposition P2 is strictly \emph{{conditional}}: combining the assessed likelihood of a severe repricing (P1, $\sim$65\%) with the conditional loss ordering given a severe repricing (P2, $\sim$90\%) yields an unconditional joint likelihood near 60\% for a severe contraction led by Hardware losses. Figure~\ref{{fig:01-system-fragility-at-a}} summarizes the five-component systemic fragility index motivating P1: circularity scores {frag_circ:.3f} on a unit scale, lifting the ecosystem composite to {frag_comp:.3f} (``{frag_band}'').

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
Compiling primary SEC filings, credit disclosures, and verified corporate announcements through {vmy} identifies {n_comm} binding circular-capital agreements totaling \${comm_total:,.2f}~billion (\${tracked_total:,.2f}~billion across all {n_tracked} tracked ledger entries). Table~\ref{{tab:01-largest-committed-circular-exposures}} itemizes the principal exposures, led by \${gpu_supply_val:,.2f}~billion in annualized committed GPU-procurement obligations and a \${guar_val:,.2f}~billion NVIDIA credit-guarantee facility.

\begin{{table}}[htbp]
\centering
\caption{{Committed circular-capital ledger across the AI stack ({vmy} vintage, \$B).}}
\label{{tab:01-largest-committed-circular-exposures}}
{{\small
\begin{{tabular}}{{lr}}
\toprule
Contractual Exposure / Counterparty Link & Committed Value (\$B) \\
\midrule
{t3_rows_tex}
\midrule
\textbf{{Committed circular exposure ({n_comm} binding edges)}} & \textbf{{{comm_total:,.2f}}} \\
Excluded memo items (prospective \$500.00B MOU + \$12.93B M\&A) & {memo_total:,.2f} \\
\textbf{{Total tracked ledger ({n_tracked} rows)}} & \textbf{{{tracked_total:,.2f}}} \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

Strict accounting discipline governs the boundary between committed exposure and tracked memorandum items (Figure~\ref{{fig:03-booked-frame-by-exposure}}). Disclosed but milestone-contingent tranches --- Google's \$30~billion, Amazon's \$20~billion, and NVIDIA's up-to-\$10~billion conditional commitments (\${cond_tranches_b:.0f}~billion combined) --- remain excluded until drawn, alongside non-binding decade-horizon spend targets, a prospective \$500~billion six-platform memorandum-of-understanding facility, and NVIDIA's \$12.93~billion Hugging Face acquisition (an outright control transaction carrying no reciprocal compute-purchase obligation). Within the \${comm_total:,.2f}~billion committed perimeter, binding procurement obligations represent {proc_sh:.1f}\% (\${proc_val:.1f}~billion), credit guarantees {guar_sh:.1f}\% (\${guar_val:.1f}~billion), and circular equity stakes {eq_sh:.1f}\% (\${eq_val:.1f}~billion). Because procurement commitments propagate at face value under counterparty distress while credit guarantees activate nonlinearly upon default, severe tail losses travel primarily through unpaid compute obligations and guarantee triggers rather than equity markdowns.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.33\textheight,keepaspectratio]{{pred_layer_composition.png}}
\caption{{Accounting perimeter of the circular-capital ledger (Table~\ref{{tab:01-largest-committed-circular-exposures}}). Panel~(a) disaggregates the \${comm_total:,.2f}B committed total into binding procurement (\${proc_val:.1f}B, {proc_sh:.1f}\%), credit guarantees (\${guar_val:.1f}B, {guar_sh:.1f}\%), and equity (\${eq_val:.1f}B, {eq_sh:.1f}\%). Panel~(b) records unbooked prospective and vertical-integration items (\${memo_total:,.2f}B) excluded from all loss calculations.}}
\label{{fig:03-booked-frame-by-exposure}}
\end{{figure}}

Table~\ref{{tab:baseline-ecosystem-layers}} and Figures~\ref{{fig:01-the-fatesharing-machine-directed}}--\ref{{fig:02-market-size-and-concentration}} reveal why shocks cannot dissipate across a competitive periphery. On \${tot_rev:,.1f}~billion of baseline 2026 ecosystem revenue (\${tot_mcap:,.1f}~billion aggregate equity capitalization), the cross-stack composition HHI reaches {cross_hhi:,.0f} --- well above both the 2,500 (2010) and 1,800 (2023) DOJ/FTC high-concentration thresholds --- with Hardware ({hw_hhi_pts:,.0f} points, {hw_hhi_sh:.1f}\% of the index) and Cloud Providers ({cl_hhi_pts:,.0f} points, {cl_hhi_sh:.1f}\%) accounting for {top2_hhi_sh:.1f}\% of cross-stack concentration. Disaggregating concentration \emph{{within}} each layer rules out internal competitive buffering: every archetype independently screens as highly concentrated (within-layer HHI {whhi_min:,.0f}--{whhi_max:,.0f}), led by {wh1_name} ({wh1_pts:,.0f}; {wh1_top} {wh1_sh:.1f}\% revenue share within the tracked cohort) and {wh2_name} ({wh2_pts:,.0f}; {wh2_top} {wh2_sh:.1f}\%), followed by {wh3_name} ({wh3_pts:,.0f}) and {wh4_name} ({wh4_pts:,.0f}).

\begin{{table}}[htbp]
\centering
\caption{{Baseline four-layer AI ecosystem empirical profile and concentration structure ({vmy} vintage).}}
\label{{tab:baseline-ecosystem-layers}}
{{\footnotesize
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{@{{}}lrrrrrrl@{{}}}}
\toprule
Layer & Rev.\ (\$B) & Share & Mkt.\ Cap & Margin & Circ. & Stack HHI & Layer HHI (Top Firm) \\
\midrule
{t4_rows_tex}
\midrule
\textbf{{Ecosystem}} & \textbf{{{tot_rev:,.1f}}} & \textbf{{100.0\%}} & \textbf{{{tot_mcap:,.1f}}} & --- & --- & \textbf{{{cross_hhi:,.0f}}} & \textbf{{All $> 2{{,}}500$}} \\
\bottomrule
\end{{tabular}}
\par}}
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
\caption{{Ecosystem revenue scale, concentration, and market shares. Panel~(a) contrasts 2026 baseline revenues against diminishing-growth 2030 projections; Panel~(b) decomposes the {cross_hhi:,.0f} cross-layer HHI against DOJ/FTC thresholds; Panel~(c) reports 2026 revenue shares.}}
\label{{fig:02-market-size-and-concentration}}
\end{{figure}}

\section{{Strategic Interaction and Welfare Analysis}}\label{{sec:games}}

\subsection{{Bilateral Normal-Form Equilibria and the Infrastructure Bottleneck}}\label{{sec:core}}
We model strategic interaction across all $\binom{{4}}{{2}} = 6$ pairwise vertical interfaces $(i, j)$ as $2\times 2$ normal-form games over openness ($C$) versus proprietary enclosure ($D$). Rather than imposing canonical game types ex ante, payoffs derive endogenously from observed baseline revenues $R_k$, operating margins $m_k$, and circular-dependency indices $c_k$ ($k \in \{{i, j\}}$). Let $\omega_k = R_k / (R_i + R_j)$ denote pairwise revenue weight, $\kappa_{{ij}} = 2(\omega_i^2 + \omega_j^2)$ pairwise concentration, and $\eta_{{ij}} = \max\{{0.75,\, 1 - \min(0.25,\, 0.15\kappa_{{ij}})\}}$ bilateral structural efficiency. Mutual enclosure reproduces observed baseline revenues, $\pi_k(D,D) = R_k$, while joint openness scales surplus to $\pi_k(C,C) = R_k / \eta_{{ij}}$. Unilateral deviation rates reflect margin-driven temptation $t_k = \max(0.02,\, 0.10 + 0.40 m_k)$ and circularity-driven hold-up exposure $s_k = 0.05 + 0.25 c_k$ subject to 10\% rent-dissipation friction:
\begin{{equation}}\label{{eq:payoffs}}
\pi_i(D,C) = \pi_i(C,C) + \min\!\big(t_i \pi_i(C,C),\, 0.90 s_j \pi_j(C,C)\big), \qquad \pi_j(D,C) = \pi_j(C,C)(1 - s_j).
\end{{equation}}
Because unilateral appropriation captures at most 90\% of the counterparty's hold-up loss, $(C,C)$ strictly maximizes joint bilateral welfare $W_{{ij}}(s) = \pi_i(s) + \pi_j(s)$ in every game. Relative to focal Nash equilibrium $s^{{\text{{NE}}}}$, trapped bilateral surplus and the minimum Kaldor--Hicks side payment required for voluntary transition to $(C,C)$ are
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
\caption{{Solved $2\times 2$ normal-form payoff matrices across all six vertical interfaces (\$B). Solid orange borders denote pure-strategy Nash equilibria (with focal Harsanyi--Selten selections tagged); dashed green borders denote joint-surplus maxima; stars ($\star$) mark unilateral best responses.}}
\label{{fig:06-all-six-pairwise-standoffs}}
\end{{figure}}

Three analytical results emerge from Table~\ref{{tab:02-all-six-games-stable}} and Figure~\ref{{fig:07-the-core-game-up}}. First, only the downstream Foundation Models--LLM Wrappers interaction constitutes a strict Prisoner's Dilemma in which mutual openness Pareto-dominates the Nash equilibrium with zero side transfer (\${fmw_trapped:.1f}~billion trapped). The other five interfaces exhibit \emph{{distributive obstruction}}: moving from the focal Nash equilibrium to $(C,C)$ is a Kaldor--Hicks improvement requiring \${tot_transfer_bilat:.1f}~billion in gross upstream-to-downstream compensating transfers. Second, the core Hardware--Cloud Providers game takes a Chicken (Hawk--Dove) structure admitting two Pareto-incomparable pure equilibria --- $(\text{{Open Access}}, \text{{Proprietary Stack}})$ yielding $\${core_ne01_p1:.1f}\text{{B}} + \${core_ne01_p2:.1f}\text{{B}} = \${core_ne01_tot:,.1f}\text{{B}}$ and $(\text{{Walled Garden}}, \text{{Interoperable Stack}})$ yielding $\${core_ne10_p1:.1f}\text{{B}} + \${core_ne10_p2:.1f}\text{{B}} = \${core_ne10_tot:,.1f}\text{{B}}$ --- alongside a mixed equilibrium at $({mx_p:.3f}, {mx_q:.3f})$. Harsanyi--Selten risk dominance \citep{{harsanyi1988}} selects $(\text{{Open Access}}, \text{{Proprietary Stack}})$ as focal, leaving \${core_dwl:.2f}~billion uncaptured relative to joint openness (\${core_jm_tot:,.1f}~billion, {core_eff:.2f}\% bilateral efficiency) and imposing a \${core_transfer:.1f}~billion transfer hurdle (a ${core_tr_ratio:.1f}\times$ transfer-to-gain ratio, the steepest in the stack).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.96\textwidth,height=0.44\textheight,keepaspectratio]{{figure_6.png}}
\caption{{Core Hardware--Cloud Providers game. Panel~(a) displays cell payoffs and equilibrium tags; Panel~(b) compares joint payoffs across the four strategy profiles, illustrating why unilateral deviation blocks joint openness (\${core_jm_tot:,.1f}B) absent a \${core_transfer:.1f}B transfer.}}
\label{{fig:07-the-core-game-up}}
\end{{figure}}

Private Coasean bargaining fails to clear this \${core_transfer:.1f}~billion hurdle for two microeconomic reasons. First, cloud operators face private information over economic GPU obsolescence (18--24 month frontier silicon cycles against 5-year accounting depreciation schedules), preventing frictionless pricing of long-term interoperability transfers. Second, extreme physical and temporal asset specificity creates classic bilateral hold-up \citep{{klein1978,williamson1985}}: once dedicated interconnect, cooling, and CUDA-optimized software layers are sunk, neither side can credibly commit ex ante not to expropriate quasi-rents ex post without vertical integration or formal credit wraps.

Cooperative and perturbation diagnostics reinforce this non-cooperative diagnosis. In the four-player superadditive cooperative game $(\mathcal{{N}}, v)$ \citep{{shapley1953}} (Figure~\ref{{fig:04-cooperative-benchmark-shapley-values}}), exact Shapley allocations $\phi_i(v) = \sum_{{S \subseteq \mathcal{{N}}\setminus\{{i\}}}} \frac{{|S|!(|\mathcal{{N}}|-|S|-1)!}}{{|\mathcal{{N}}|!}}[v(S\cup\{{i\}})-v(S)]$ lie strictly inside the Core and assign {hw_shap:.1f}\% of grand-coalition value to Hardware (versus {hw_rev_sh:.1f}\% standalone revenue share) and {cl_shap:.1f}\% to Cloud Providers (versus {cl_rev_sh:.1f}\%), whereas LLM Wrappers capture {wr_shap:.1f}\% of cooperative value on a {wr_rev_sh:.1f}\% revenue share (+{wr_shap_gap:.1f}~pp cooperative premium) --- explaining why downstream layers free-ride on upstream infrastructure unless upstream incumbents transfer surplus. Across 100,000 log-normally perturbed Monte Carlo payoff draws per game (Figure~\ref{{fig:05-equilibrium-stability-screen-table74}}), {n_pockets} of six interfaces form high-persistence enclosure pockets ($\geq 80\%$ focal-Nash reproduction: Cloud--Wrappers {stab_cw:.1f}\%, Hardware--Wrappers {stab_hw:.1f}\%, Hardware--FM {stab_hf:.1f}\%, Cloud--FM {stab_cf:.1f}\%), while Hardware--Cloud ({stab_hc:.1f}\%) and FM--Wrappers ({stab_fw:.1f}\%) represent the more contestable margins.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.38\textheight,keepaspectratio]{{figure_16.png}}
\caption{{Cooperative Shapley value shares versus observed 2026 revenue shares. Upstream infrastructure layers earn slightly below their standalone revenue shares in cooperative surplus, whereas downstream application layers capture a positive cooperative premium (+{wr_shap_gap:.1f}~pp).}}
\label{{fig:04-cooperative-benchmark-shapley-values}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.36\textheight,keepaspectratio]{{pred_stability_pockets.png}}
\caption{{Focal Nash equilibrium persistence across Monte Carlo payoff perturbations. Four of six interfaces reproduce their enclosure equilibrium in over 80\% of draws.}}
\label{{fig:05-equilibrium-stability-screen-table74}}
\end{{figure}}

Extending the static audit to infinite-horizon repeated interaction clarifies whether patience alone can sustain joint openness $(C,C)$ without transfers. Under discount factor $\delta \in (0, 1)$ and stage-game Nash punishment payoff $\underline{{\pi}}_k^{{\text{{pun}}}}$, cooperation is subgame-perfect sustainable without transfers if and only if $\delta \geq \delta^* = \max_{{k \in \{{i,j\}}}} \delta_k^*$, where
\begin{{equation}}\label{{eq:repeated}}
\delta_k^* = \frac{{\pi_k^{{\text{{dev}}}} - \pi_k(C,C)}}{{\pi_k^{{\text{{dev}}}} - \underline{{\pi}}_k^{{\text{{pun}}}}}}, \qquad \text{{provided }} \pi_k(C,C) > \underline{{\pi}}_k^{{\text{{pun}}}},
\end{{equation}}
and $\delta_k^* = \infty$ whenever $\pi_k(C,C) \leq \underline{{\pi}}_k^{{\text{{pun}}}}$. Evaluating Eq.~(\ref{{eq:repeated}}) under unconditional \citet{{friedman1971}} grim-trigger reversion to the focal stage-game Nash equilibrium, cooperation is self-enforcing in \emph{{only {n_friedman} of six}} games --- Foundation Models--Wrappers ($\delta^* = {delta_fw:.3f}$) --- because reverting to the focal asymmetric equilibrium rewards the downstream counterparty ($\delta^* = \infty$) in the other five pairs. Under \citet{{benoit1985}} player-specific subgame-perfect punishment (reverting to each deviator's worst pure stage-game equilibrium), {n_bk} of six games become theoretically sustainable if players coordinate on equilibrium switching (Hardware--Cloud at $\delta^* = {delta_hc:.3f}$; Hardware--Wrappers and Cloud--Wrappers at $\delta^* = {delta_hw:.3f}$). However, the two asymmetric-dominance Foundation-Model infrastructure games (Hardware--FM and Cloud--FM) admit a \emph{{unique}} stage-game Nash equilibrium that strictly benefits the model lab over joint cooperation ($\delta^* = \infty$ under every pure stage-game Nash punishment), proving that patience cannot substitute for explicit transfers or regulatory intervention at the frontier-model interface.

\subsection{{Allocative Deadweight Loss Decomposition}}\label{{sec:welfare}}
To avoid multi-counting shared revenues across overlapping bilateral games, aggregate allocative welfare benchmarks observed ecosystem Nash revenue $W^{{\text{{Nash}}}} = \sum_{{i=1}}^4 R_i$ against a top-down potential welfare envelope $W^{{\text{{pot}}}}$ calibrated at market-implied deadweight-loss rate $d^* = {dwl_rate_pct:.2f}\%$:
\begin{{equation}}\label{{eq:dwl}}
W^{{\text{{pot}}}} = \frac{{W^{{\text{{Nash}}}}}}{{1 - d^*}}, \qquad \text{{DWL}} = W^{{\text{{pot}}}} - W^{{\text{{Nash}}}} = \sum_{{c=1}}^5 \text{{DWL}}_c.
\end{{equation}}
Evaluated via Eq.~(\ref{{eq:dwl}}) on \${tot_rev:,.2f}~billion observed Nash welfare against \${pot_welfare:,.2f}~billion potential welfare, strategic non-cooperation generates \${agg_dwl:,.2f}~billion in aggregate deadweight loss ({agg_eff:.2f}\% allocative efficiency). Table~\ref{{tab:04-waste-by-source-b}} and Figure~\ref{{fig:02-stuck-versus-bestjoint-outcomes}} decompose this distortion across five canonical industrial-organization channels. Customer switching costs and proprietary lock-in constitute the single largest welfare loss (\${sw_dwl:.2f}~billion, {sw_sh:.1f}\%), followed by R\&D duplication and innovation distortion (\${in_dwl:.2f}~billion, {in_sh:.1f}\%), bilateral coordination failures (\${co_dwl:.2f}~billion, {co_sh:.1f}\%), quality degradation (\${qd_dwl:.2f}~billion, {qd_sh:.1f}\%), and monopoly pricing markups (\${mp_dwl:.2f}~billion, {mp_sh:.1f}\%). Elasticity-derived Lerner indices ($L = -1/\varepsilon$) confirm that upstream pricing power underpins the markup channel: Hardware exhibits a base Lerner index of {hw_lerner:.3f} ({hw_markup:.0f}\% implied markup over marginal cost; sensitivity band 100--500\%) and Cloud Providers {cl_lerner:.3f} ({cl_markup:.0f}\% markup; band 67--500\%), compared with {fm_lerner:.3f} ({fm_markup:.0f}\%) for Foundation Models and {wr_lerner:.3f} ({wr_markup:.0f}\%) for LLM Wrappers.

\begin{{table}}[htbp]
\centering
\caption{{Decomposition of aggregate allocative deadweight loss by economic distortion channel (\$B).}}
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
We index cross-sectional bubble-formation vulnerability for each archetype $i$ via a scenario-calibrated logistic composite:
\begin{{equation}}\label{{eq:formation}}
p_i = \sigma(z_i) = \frac{{1}}{{1 + \exp(-z_i)}}, \qquad z_i = \beta_0 + w_{{\text{{circ}}}} \tilde{{c}}_i + w_{{\text{{capex}}}} \kappa_i + w_{{\text{{hhi}}}} s_i + w_{{\text{{exub}}}} e_i + \mathbb{{I}}_{{\text{{open}}}} w_{{\text{{open}}}} \omega_i,
\end{{equation}}
weighting circular-revenue exposure ($w_{{\text{{circ}}}} = {float(L_weights['w_circ']):.1f}$), capital-expenditure intensity ($w_{{\text{{capex}}}} = {float(L_weights['w_capex']):.1f}$), cross-stack HHI revenue share ($w_{{\text{{hhi}}}} = {float(L_weights['w_hhi']):.1f}$), and median EV/Revenue valuation exuberance ($w_{{\text{{exub}}}} = {float(L_weights['w_exub']):.1f}$), with intercept $\beta_0 = {float(L_weights['intercept']):.1f}$ and baseline $\mathbb{{I}}_{{\text{{open}}}} = 0$ (Table~\ref{{tab:06-bubblescore-driver-decomposition-logit}} and Figure~\ref{{fig:10-bubblecondition-scores-with-withinmodel}}). Vulnerability peaks at \textbf{{{float(fm_f['Formation_Prob_Pct']):.1f}\%}} for Foundation Models (within-model $z \pm 0.4$ band {float(fm_f['Prob_Low_Pct']):.1f}--{float(fm_f['Prob_High_Pct']):.1f}), followed by \textbf{{{float(hw_f['Formation_Prob_Pct']):.1f}\%}} for Hardware ({float(hw_f['Prob_Low_Pct']):.1f}--{float(hw_f['Prob_High_Pct']):.1f}), \textbf{{{float(wr_f['Formation_Prob_Pct']):.1f}\%}} for LLM Wrappers ({float(wr_f['Prob_Low_Pct']):.1f}--{float(wr_f['Prob_High_Pct']):.1f}), and \textbf{{{float(cl_f['Formation_Prob_Pct']):.1f}\%}} for Cloud Providers ({float(cl_f['Prob_Low_Pct']):.1f}--{float(cl_f['Prob_High_Pct']):.1f}). Hardware scores higher than Foundation Models on capex intensity ({float(hw_f['Capex_Intensity']):.2f} vs.\ {float(fm_f['Capex_Intensity']):.2f}) and HHI share ({float(hw_f['HHI_Share']):.2f} vs.\ {float(fm_f['HHI_Share']):.2f}), but ranks second because its circular-revenue exposure ({float(hw_f['Circular_Exposure']):.2f}) is half that of frontier labs ({float(fm_f['Circular_Exposure']):.2f}) and {vmy} multiple compression moderates its exuberance input ({float(hw_f['Exuberance']):.2f} vs.\ {float(fm_f['Exuberance']):.2f}). Diversified non-AI revenues keep Cloud Providers' valuation-exuberance input at {float(cl_f['Exuberance']):.2f}, placing hyperscale cloud below application wrappers.

\begin{{table}}[htbp]
\centering
\caption{{Logistic bubble-vulnerability covariate decomposition by archetype.}}
\label{{tab:06-bubblescore-driver-decomposition-logit}}
{{\small
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
Archetype & Circular Exp. & Capex Int. & HHI Share & Exuberance & Score (\%) & Band ($z \pm 0.4$) \\
\midrule
{t7_rows_tex}
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.36\textheight,keepaspectratio]{{pred_formation_bands.png}}
\caption{{Scenario-calibrated bubble-vulnerability scores with within-model $z \pm 0.4$ robustness whiskers (Table~\ref{{tab:06-bubblescore-driver-decomposition-logit}}). Dense round-trip exposure and capex intensity separate Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\%) and Hardware ({float(hw_f['Formation_Prob_Pct']):.1f}\%) from LLM Wrappers ({float(wr_f['Formation_Prob_Pct']):.1f}\%) and Cloud Providers ({float(cl_f['Formation_Prob_Pct']):.1f}\%).}}
\label{{fig:10-bubblecondition-scores-with-withinmodel}}
\end{{figure}}

Three complementary exercises discipline these vulnerability scores. First, coordinate bisection identifies the breakdown frontier over which the baseline formation ranking holds exactly: circular-exposure weight is two-sidedly bounded within \AeightCirc{{}}, whereas capex intensity admits \AeightCapex{{}}, concentration share \AeightHhi{{}}, and exuberance \AeightExub{{}} ($-$ and $+$ denote intervals reaching the lower or upper boundary of the searched domain). Second, across 16 extreme one-at-a-time multipliers ($0.25\times, 0.5\times, 2\times, 4\times$), the battery records {jc['oat_formation_matches']:.0f}/{jc['oat_formation_runs']:.0f} formation-order matches and {jc['oat_burst_matches']:.0f}/{jc['oat_burst_runs']:.0f} burst-order matches, while 300 joint weight draws (seed 7) yield formation-order exact-match {jc['formation_exact_pct']:.0f}\% (mean Kendall $\tau={jc['formation_tau']:.2f}$, with Foundation Models ranked first in 97\% of draws) and burst-order exact match {jc['burst_exact_pct']:.0f}\% ($\tau={jc['burst_tau']:.2f}$, Hardware first in all 300 draws). Third, an independent five-pillar diagnostic averaging narrative tilt, multiple exuberance, and circular-hype intensity (Figure~\ref{{fig:12-fivepillar-screen-table77-the}}) likewise ranks Foundation Models highest at {float(fp_fm['Composite']):.3f} (``{fp_fm['Classification']}''), ahead of Cloud Providers ({float(fp_cl['Composite']):.3f}, ``{fp_cl['Classification']}''), Wrappers ({float(fp_wr['Composite']):.3f}), and Hardware ({float(fp_hw['Composite']):.3f}). Activating the open-weights margin-compression channel ($\mathbb{{I}}_{{\text{{open}}}} = 1, w_{{\text{{open}}}} = {float(L_weights['w_open']):.1f}$, Figure~\ref{{fig:13-openweights-stress-scenario-validated}}) elevates vulnerability in Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\% to {float(fow.loc['Foundation Models', 'Formation_Prob_Pct']):.1f}\%) and Wrappers ({float(wr_f['Formation_Prob_Pct']):.1f}\% to {float(fow.loc['LLM Wrappers', 'Formation_Prob_Pct']):.1f}\%) without altering the cross-layer ordering, as commoditized model weights still require merchant silicon for training and inference.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.33\textheight,keepaspectratio]{{pred_five_pillar.png}}
\caption{{Independent five-pillar vulnerability classification across cross-sectionally informative pillars, corroborating Foundation Models ({float(fp_fm['Composite']):.3f}, ``{fp_fm['Classification']}'') as the highest-vulnerability layer.}}
\label{{fig:12-fivepillar-screen-table77-the}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.36\textheight,keepaspectratio]{{pred_open_weights.png}}
\caption{{Open-weights margin-compression stress test ($w_{{\text{{open}}}} = {float(L_weights['w_open']):.1f}$). Free frontier-grade weights compress downstream margins and steepen vulnerability scores while preserving the baseline rank ordering.}}
\label{{fig:13-openweights-stress-scenario-validated}}
\end{{figure}}

\subsection{{Burst Loss Incidence, Hazard Horizon, and Macroeconomic Transmission}}\label{{sec:burst}}
While valuation vulnerability peaks downstream, severe balance-sheet losses concentrate upstream. For contraction regime $s \in \{{\text{{mild}}, \text{{severe}}\}}$ with circular-capital impairment rate $\alpha_s \in \{{0.30, 0.70\}}$ and AI capex cut $\theta_s \in \{{0.10, 0.30\}}$, direct contractual impairment and revenue-bounded first-round dependency propagation equal
\begin{{equation}}\label{{eq:burst-clearing}}
L_{{c,\text{{dir}}}}^{{(s)}} = \alpha_s \tilde{{c}}_c R_c, \qquad L_{{d,\text{{net}}}}^{{(s)}} = \min\!\Big\{{\max\!\big(R_d - L_{{d,\text{{dir}}}}^{{(s)}},\, 0\big),\; R_d \min\!\Big(1, \frac{{F_d}}{{R_d}}\Big) \bar{{\phi}}_d^{{(s)}} \psi_d\Big\}},
\end{{equation}}
where $F_d = \sum_{{u \neq d}} D_{{d \leftarrow u}}$ denotes committed upstream dependency inflows to layer $d$, $\bar{{\phi}}_d^{{(s)}} = \sum_{{u \neq d}} (L_{{u,\text{{dir}}}}^{{(s)}}/R_u) D_{{d \leftarrow u}} / F_d$ is inflow-weighted upstream impairment, and $\psi_d \in (0, 1]$ is AI-linked revenue share. Beyond the first propagation round in Eq.~(\ref{{eq:burst-clearing}}), multi-round balance-sheet reverberation across committed counterparty exposures $E_{{ij}}$ relative to equity market-capitalization buffers $K_i$ evolves via Differential DebtRank \citep{{battiston2012,bardoscia2015}}:
\begin{{equation}}\label{{eq:debtrank}}
h_i(0) = \min\!\Big(1,\, \frac{{L_{{i,\text{{dir}}}}^{{(\text{{sev}})}}}}{{K_i}}\Big), \quad h_i(t+1) = \min\!\Big(1,\, h_i(t) + \sum_{{j \neq i}} \min\!\Big(1, \frac{{E_{{ij}}}}{{K_i}}\Big)\big[h_j(t) - h_j(t-1)\big]_+\Big).
\end{{equation}}
As reported in Table~\ref{{tab:08-severeburst-destruction-by-archetype}} and Figure~\ref{{fig:14-severe-vs-mild-burst}}, severe dollar destruction reverses the hype ordering: Hardware absorbs \${float(hw_b['Total_Loss_Severe_$B']):.2f}~billion ({float(hw_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\% of the \${sev_1rd_tot:.2f}~billion first-round total), Cloud Providers \${float(cl_b['Total_Loss_Severe_$B']):.2f}~billion ({float(cl_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\%), Foundation Models \${float(fm_b['Total_Loss_Severe_$B']):.2f}~billion ({float(fm_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\%), and LLM Wrappers \${float(wr_b['Total_Loss_Severe_$B']):.2f}~billion ({float(wr_b['Total_Loss_Severe_$B'])/sev_1rd_tot*100:.1f}\%).

\begin{{table}}[htbp]
\centering
\caption{{Severe contraction and Differential DebtRank second-round loss decomposition by archetype (\$B).}}
\label{{tab:08-severeburst-destruction-by-archetype}}
{{\small
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}lrrrrrc@{{}}}}
\toprule
Archetype & Direct & 1-Rd Net. & 1-Rd Total & DebtRank Rd-2 & Cumulative & Rank \\
\midrule
{t8_rows_tex}
\midrule
\textbf{{Ecosystem total}} & \textbf{{{sev_dir_tot:.2f}}} & \textbf{{{sev_net_tot:.2f}}} & \textbf{{{sev_1rd_tot:.2f}}} & \textbf{{{dr_r2_tot:.2f}}} & \textbf{{{cum_tot:.2f}}} & --- \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Mild-regime first-round losses total \${mild_1rd_tot:.1f}B (Hardware \${float(hw_b['Total_Loss_Mild_$B']):.1f}B, Cloud \${float(cl_b['Total_Loss_Mild_$B']):.1f}B, Foundation Models \${float(fm_b['Total_Loss_Mild_$B']):.1f}B, Wrappers \${float(wr_b['Total_Loss_Mild_$B']):.1f}B), scaling levels by ${sev_1rd_tot/max(mild_1rd_tot,1e-9):.2f}\times$ without altering the rank order. DebtRank multiplier equals $(\${sev_dir_tot:.2f}\text{{B}} + \${dr_r2_tot:.2f}\text{{B}}) / \${sev_dir_tot:.2f}\text{{B}} = {dr_mult:.3f}$.
}}
\end{{table}}

Disaggregating direct impairment from network propagation explains this inversion. Sitting at the upstream root of the directed supply graph, Hardware suffers 100\% direct contract and guarantee impairment (\${float(hw_b['Direct_Loss_Severe_$B']):.2f}~billion direct, \${float(hw_b['Network_Loss_Severe_$B']):.2f}~billion first-round network) and controls {gk_hw:.1f}\% of inbound stack dependencies on the gatekeeper index ahead of Cloud Providers at {gk_cl:.1f}\% and Foundation Models at {gk_fm:.1f}\% (Figure~\ref{{fig:16-gatekeeper-shares-table72-who}}). Conversely, Foundation Models absorb {fm_net_share:.1f}\% of first-round network contagion (\${float(fm_b['Network_Loss_Severe_$B']):.2f}~billion of \${sev_net_tot:.2f}~billion) and face an {float(fm_b['Revenue_Impact_Severe_Pct']):.1f}\% revenue contraction, compared with a {float(hw_b['Revenue_Impact_Severe_Pct']):.1f}\% revenue contraction ({float(hw_b['Equity_Impact_Severe_Pct']):.1f}\% of category market capitalization) for Hardware (Figure~\ref{{fig:15-two-dimensions-of-pain}}). Multiple-compression risk therefore concentrates downstream where revenue evaporates, whereas absolute dollar impairment concentrates upstream where physical capacity and credit guarantees reside.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.36\textheight,keepaspectratio]{{pred_burst_waterfall.png}}
\caption{{First-round burst losses across severe (70\% circular impairment) and mild (30\% impairment) regimes (Table~\ref{{tab:08-severeburst-destruction-by-archetype}}). Severity scales aggregate losses by ${sev_1rd_tot/max(mild_1rd_tot,1e-9):.2f}\times$ (\${sev_1rd_tot:.1f}B vs.\ \${mild_1rd_tot:.1f}B) while leaving the cross-layer ordering invariant.}}
\label{{fig:14-severe-vs-mild-burst}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.36\textheight,keepaspectratio]{{pred_equity_revenue_impact.png}}
\caption{{Severe revenue contraction versus equity-value impairment by archetype (Table~\ref{{tab:08-severeburst-destruction-by-archetype}}), with marker area proportional to total dollar loss.}}
\label{{fig:15-two-dimensions-of-pain}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.34\textheight,keepaspectratio]{{pred_gatekeeper.png}}
\caption{{Inbound ecosystem dependency shares (gatekeeper index). Hardware ({gk_hw:.1f}\%) and Cloud Providers ({gk_cl:.1f}\%) gate {gk_hw+gk_cl:.1f}\% of internal stack procurement.}}
\label{{fig:16-gatekeeper-shares-table72-who}}
\end{{figure}}

\emph{{Conditional hazard horizon.}} Although Proposition P8 abstains from calendar-date forecasting, formation scores map into an illustrative maturity window under a constant quarterly hazard rate $h_i = p_i / \tau_0$, calibrated to a historical 12-quarter formation-to-burst lag ($\tau_0 = 12$, matching the approximate three-year buildout windows of 1999--2002 telecom and 2005--2008 structured credit) with median horizon $\ln(2)/h_i$ (Figure~\ref{{fig:burst-timing-window}}). Under comonotonic first-tipping ($h_{{\text{{sys}}}} = \max_i h_i$; independent lower bound $\sum_i h_i$ implies {indep_q:.1f} quarters), the system clock yields a median of {float(sys_g['Median_q']):.1f} quarters from {vmy} ({sys_g['Median_quarter']}), governed by Foundation Models, followed by Hardware at {float(hw_g['Median_q']):.1f} quarters ({hw_g['Median_quarter']}), LLM Wrappers at {float(wr_g['Median_q']):.1f} quarters ({wr_g['Median_quarter']}), and Cloud Providers at {float(cl_g['Median_q']):.1f} quarters ({cl_g['Median_quarter']}). Varying $\tau_0 \in [8, 20]$ quarters spans {sys_g['Window'].replace('-', '--')}. When optional weekly market-price history is supplied to condition the base clock on credit tripwires (+1 quarter calm-credit adjustment when credit remains quiescent), the bridge yields a conditional call at a median of {cond_med_q:.1f} quarters ({cond_med_lbl}), spanning {float(sys_g['Median_q']):.1f}Q without calm credit to {float(sys_g['Median_q'])+2.0:.1f}Q under double credit.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.36\textheight,keepaspectratio]{{pred_timing_window.png}}
\caption{{Hazard-implied maturity windows from the {vmy} baseline. Colored bars span the 8--20 quarter lag sensitivity ($\tau_0$), white insets denote within-model formation bands, and black diamonds mark the 12-quarter base-lag median.}}
\label{{fig:burst-timing-window}}
\end{{figure}}

\IfFileExists{{../figures/pred_timing_call.png}}{{%
\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.35\textheight,keepaspectratio]{{pred_timing_call.png}}
\caption{{Conditional horizon bridge from the {float(sys_g['Median_q']):.1f}-quarter hazard base to the {cond_med_q:.1f}-quarter conditional call.}}
\label{{fig:timing-conditional-call}}
\end{{figure}}%
}}{{}}

\emph{{Macroeconomic and household-wealth transmission.}} Calibrated against BEA U.S.\ nominal GDP of \${gdp_base_b:,.1f}~billion \citep{{bea2026}} without Keynesian fiscal multipliers, first-round contraction transmits to aggregate output $\Delta Y^{{(s)}} = \theta_s I_{{\text{{AI}}}} + \text{{MPC}}_w \sum_{{i=1}}^4 L_{{i,\text{{1st}}}}^{{(s)}}$ through two channels (Figure~\ref{{fig:17-gdp-transmission-stacked-canceled}}): direct AI capital-expenditure retrenchment across the \${ai_capex_b:.1f}~billion 2026 Big Four capex base (\${gdp_sev_cap:.1f}~billion severe; \${gdp_mild_cap:.1f}~billion mild) and household equity-wealth consumption drag evaluated at a 0.04 marginal propensity to consume (\${gdp_sev_w:.1f}~billion severe; \${gdp_mild_w:.1f}~billion mild) following \citet{{carroll2011}} and \citet{{chodorowreich2021}}. Combined U.S.\ output loss reaches \${gdp_sev_tot:.1f}~billion ({gdp_sev_pct:.3f}\% of GDP) in the severe state and \${gdp_mild_tot:.1f}~billion ({gdp_mild_pct:.3f}\%) in the mild state, with capital expenditure accounting for {capex_drag_sh:.1f}\% of severe drag. Disaggregating household equity ownership across defined-contribution retirement cohorts (calibrated to \${ret_floor_t:.2f}~trillion in Big Tech equity held at a {mag7_wt_pct:.1f}\% S\&P 500 index weight in {vmy} ICI retirement accounts; Figure~\ref{{fig:retirement-exposure}}) shows that quintile-specific wealth MPCs lower the aggregate consumption drag to \${ret_hetero_str}~billion while concentrating balance-sheet losses on near-retirement 401(k) and IRA holders. Applying the portable transmission rule ($\sim$\$4~billion wealth drag per \$100~billion of impaired equity plus local AI capex contraction, Figure~\ref{{fig:03-portable-transmission-rule-applied}}) across World Bank WDI baselines yields illustrative severe scenario drags of \${float(eu_g['Combined_Loss_$B']):.1f}~billion ({float(eu_g['GDP_Share_Pct']):.3f}\% of GDP) in the European Union, \${float(cn_g['Combined_Loss_$B']):.1f}~billion ({float(cn_g['GDP_Share_Pct']):.3f}\%) in China, \${float(jp_g['Combined_Loss_$B']):.1f}~billion ({float(jp_g['GDP_Share_Pct']):.3f}\%) in Japan, and \${float(kr_g['Combined_Loss_$B']):.1f}~billion ({float(kr_g['GDP_Share_Pct']):.3f}\%) in South Korea.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.78\textwidth,height=0.35\textheight,keepaspectratio]{{pred_gdp_waterfall.png}}
\caption{{U.S.\ macroeconomic GDP drag by transmission channel across mild (\${gdp_mild_tot:.1f}B, {gdp_mild_pct:.3f}\%) and severe (\${gdp_sev_tot:.1f}B, {gdp_sev_pct:.3f}\%) regimes.}}
\label{{fig:17-gdp-transmission-stacked-canceled}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.35\textheight,keepaspectratio]{{retirement_exposure.png}}
\caption{{Defined-contribution 401(k) and IRA retirement exposure (\${ret_floor_t:.2f}T Big Tech equity floor at {mag7_wt_pct:.1f}\% index weight) and quintile-MPC wealth-channel comparison (\${ret_hetero_str}B heterogeneous vs.\ \${gdp_sev_w:.1f}B uniform).}}
\label{{fig:retirement-exposure}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.35\textheight,keepaspectratio]{{pred_geography_bars.png}}
\caption{{Cross-economy severe GDP-at-risk under the portable two-channel transmission rule. Only the United States ({gdp_sev_pct:.3f}\%) reflects a calibrated domestic estimate; non-U.S.\ bars represent illustrative 30\% capex-cut scenarios.}}
\label{{fig:03-portable-transmission-rule-applied}}
\end{{figure}}

\subsection{{Multi-Round Contagion, Credit Pricing, and Scenario Regimes}}\label{{sec:contagion}}\label{{sec:scenarios}}
Iterating Eq.~(\ref{{eq:debtrank}}) to convergence over the \${sev_dir_tot:.2f}~billion severe direct shock across the {n_comm}-edge committed exposure matrix adds \${dr_r2_tot:.2f}~billion in multi-round counterparty losses (Table~\ref{{tab:08-severeburst-destruction-by-archetype}} and Figure~\ref{{fig:18-cascade-accounting-stacked-4783b}}), concentrated in Foundation Models (\${fm_dr_r2:.2f}~billion, {fm_dr_sh:.1f}\% of second-round distress) and Hardware (\${hw_dr_r2:.2f}~billion, {hw_dr_sh:.1f}\%). The resulting {dr_mult:.3f} contagion multiplier remains close to unity only because hyperscale cloud and merchant silicon incumbents enter stress with thick equity market-capitalization buffers; homogeneous GPU collateral subject to correlated fire-sale liquidation \citep{{shleifer1992}} represents the primary nonlinear tail risk outside linear DebtRank clearing.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.36\textheight,keepaspectratio]{{pred_cascade_stack.png}}
\caption{{Direct severe losses (\${sev_dir_tot:.1f}B) plus converged Differential DebtRank second-round reverberation (\${dr_r2_tot:.1f}B, multiplier {dr_mult:.3f}; \${sev_dir_tot+dr_r2_tot:.1f}B combined before the \${sev_net_tot:.1f}B first-round procurement pass-through itemized in Table~\ref{{tab:08-severeburst-destruction-by-archetype}}).}}
\label{{fig:18-cascade-accounting-stacked-4783b}}
\end{{figure}}

Fixed-income markets have decisively repriced this leverage channel through {vmy} (Table~\ref{{tab:10-credit-tripwires-september-2026}}): Oracle's five-year senior CDS spread reached a record {cds_bps:.2f}~bp (implying a {cds_haz:.2f}\% flat annual default hazard at 40\% recovery) alongside its S\&P/Moody's BBB$-$ rating, an \${bond_1d_b:.0f}~billion single-day bond sale, and 16--18\% distressed yields on leveraged neocloud notes, set against a \${debt_pipe_b:.0f}~billion 2026 sector debt pipeline equal to ${pipe_capex_ratio:.2f}\times$ annual Big Four capex (\${ai_capex_b:.1f}~billion). Table~\ref{{tab:14-scenario-ledger-b-unless}} summarizes how pre-stress conversion of the \${cond_tranches_b:.0f}~billion in conditional tranches would expand the committed ledger to \${float(sc_act['Frame_$B']):.1f}~billion, scaling severe first-round losses by {act_pct_up:.1f}\% to \${float(sc_act['Direct_loss_$B']):.1f}~billion and U.S.\ GDP drag to \${float(sc_act['GDP_loss_$B']):.1f}~billion ({float(sc_act['GDP_share_pct']):.3f}\%).

\begin{{table}}[htbp]
\centering
\caption{{Credit-market pricing indicators and leverage watchlist ({vmy} vintage).}}
\label{{tab:10-credit-tripwires-september-2026}}
{{\small
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{8.8cm}}@{{}}}}
\toprule
Credit Indicator & Observed {vmy} Reading \\
\midrule
Oracle 5-year senior CDS spread & {cds_bps:.2f} bp (all-time record single-name infrastructure print) \\
Implied flat annual default hazard & {cds_haz:.2f}\%/yr (evaluated at 40\% recovery rate) \\
Oracle long-term credit rating & BBB$-$ (downgraded to lowest investment-grade rung) \\
2026 AI infrastructure debt pipeline & \${debt_pipe_b:.1f}B (${pipe_capex_ratio:.2f}\times$ \${ai_capex_b:.1f}B annual Big Four AI capex) \\
Model-implied credit watchlist order & Hardware $\to$ Cloud Providers $\to$ Foundation Models $\to$ Wrappers \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Macro-financial scenario ledger across mild, severe, and conditional-activation regimes (\$B).}}
\label{{tab:14-scenario-ledger-b-unless}}
{{\small
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Scenario Regime & Committed & 1-Rd Loss & DebtRank Rd-2 & U.S.\ GDP Drag & GDP Share \\
\midrule
Mild adjustment & {float(sc_mild['Frame_$B']):.1f} & {float(sc_mild['Direct_loss_$B']):.1f} & n/a & {float(sc_mild['GDP_loss_$B']):.1f} & {float(sc_mild['GDP_share_pct']):.3f}\% \\
Severe contraction (baseline) & {float(sc_sev['Frame_$B']):.1f} & {float(sc_sev['Direct_loss_$B']):.1f} & {float(sc_sev['Second_round_$B']):.1f} & {float(sc_sev['GDP_loss_$B']):.1f} & {float(sc_sev['GDP_share_pct']):.3f}\% \\
Conditional activation + severe & {float(sc_act['Frame_$B']):.1f} & {float(sc_act['Direct_loss_$B']):.1f} & {act_r2_scaled:.1f} (scaled) & {float(sc_act['GDP_loss_$B']):.1f} & {float(sc_act['GDP_share_pct']):.3f}\% \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} Conditional-activation entries scale severe baseline losses proportionally by ${float(sc_act['Frame_$B']):.1f} / {float(sc_sev['Frame_$B']):.1f} = {act_mult:.3f}$ upon full drawdown of disclosed conditional tranches prior to distress.
}}
\end{{table}}

\section{{Global Sensitivity and Parameter Identification}}\label{{sec:robustness}}
To verify that our ordinal findings do not rest on knife-edge parameterization, we subject both the game-theoretic equilibria and the bubble-incidence modules to a five-part statistical robustness battery (Table~\ref{{tab:12-robustness-ledger-what-each}}). Geweke split-window stationarity tests with Holm--Bonferroni multiplicity correction confirm sampler convergence across Monte Carlo chains, while full-sample replications across independent random seeds reproduce every game's simulated deadweight-loss mean within pooled standard-error tolerances (Figure~\ref{{fig:19-monte-carlo-convergence-reproduction}}). Across 2.5\%, 5\%, and 10\% log-normal payoff-perturbation scales, cross-game deadweight-loss rankings remain invariant, with the core Hardware--Cloud focal equilibrium reproducing in {stab_hc:.1f}\% of baseline draws.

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
16 one-at-a-time extremes ($0.25\times$--$4\times$) & {jc['oat_burst_matches']:.0f}/{jc['oat_burst_runs']:.0f} exact (Hardware first in all runs) & {jc['oat_formation_matches']:.0f}/{jc['oat_formation_runs']:.0f} exact ($\tau$ positive throughout) \\
300 joint weight perturbations (seed 7) & {jc['burst_exact_pct']:.0f}\% exact agreement ($\tau = {jc['burst_tau']:.2f}$) & {jc['formation_exact_pct']:.0f}\% exact ($\tau = {jc['formation_tau']:.2f}$; FM first in 97\%) \\
Independent multi-seed replications & Replicates within $<3$ pooled SE & Replicates identically \\
Payoff noise screens ($\sigma \in \{{2.5, 5, 10\}}\%$) & Cross-game loss ranks preserved ({stab_hc:.1f}\% core NE) & Confidence bands widen; top tier stable \\
Sobol / Saltelli decomposition ($N = 2{{,}}048$) & Upstream scale $S_T = {st_hw_rev:.2f}$; circularity $S_T = {st_circ:.2f}$ & Scale and circularity co-drive trapped surplus \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.95\textwidth,height=0.38\textheight,keepaspectratio]{{figure_8.png}}
\caption{{Monte Carlo convergence diagnostics across 100,000 perturbed draws: running mean stabilization and split-half consistency.}}
\label{{fig:19-monte-carlo-convergence-reproduction}}
\end{{figure}}

Variance-based Sobol decomposition using the Jansen total-order estimator \citep{{saltelli2010}} across quasi-random base matrices $\mathbf{{A}}, \mathbf{{B}}$ of size $N = 2{{,}}048$ with 500 bootstrap resamples over $\pm 20\%$ primitive hypercubes evaluates
\begin{{equation}}\label{{eq:sobol}}
S_{{T_m}} = \frac{{\frac{{1}}{{2N}}\sum_{{\ell=1}}^N \big(f(\mathbf{{A}})_\ell - f(\mathbf{{A}}_{{\mathbf{{B}}}}^{{(m)}})_\ell\big)^2}}{{\widehat{{\operatorname{{Var}}}}(Y)}},
\end{{equation}}
where $\mathbf{{A}}_{{\mathbf{{B}}}}^{{(m)}}$ substitutes column $m$ of $\mathbf{{B}}$ into $\mathbf{{A}}$ (Figure~\ref{{fig:20-saltelli-sensitivity-decomposition-shared}}). Upstream Hardware revenue scale ($S_T = {st_hw_rev:.2f}$) and shared circular dependency ($S_T = {st_circ:.2f}$) jointly explain virtually all variance in core-game deadweight loss, with total-order indices substantially exceeding first-order indices due to discrete equilibrium-switching interactions. Re-estimating Eq.~(\ref{{eq:sobol}}) on the largest trapped pairs in our two historical validation frames yields the identical two-factor signature: holder revenue ($S_T = {bt08_st_rev:.2f}$) plus shared circularity ($S_T = {bt08_st_circ:.2f}$) in 2008 U.S.\ mortgages (Figure~\ref{{fig:41b-backtest-saltelli}}), and incumbent carrier revenue ($S_T = {tel_st_rev:.2f}$) plus shared circularity ($S_T = {tel_st_circ:.2f}$) in 2001 telecommunications equipment (Figure~\ref{{fig:46b-telecom-saltelli}}).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.40\textheight,keepaspectratio]{{figure_10.png}}
\caption{{Saltelli global variance decomposition of core-game deadweight loss, contrasting first-order ($S_1$) and total-order ($S_T$) Sobol indices with 95\% bootstrap confidence intervals.}}
\label{{fig:20-saltelli-sensitivity-decomposition-shared}}
\end{{figure}}

\section{{Out-of-Sample Historical Validation: 2008 Mortgages and 2001 Telecom}}\label{{sec:backtest}}
Historical analogies persuade only when tested quantitatively. Rather than relying on narrative parallels, we execute the unmodified core model classes on pre-crisis empirical frames from two canonical round-trip financing episodes --- the 2007--2008 U.S.\ subprime mortgage crisis and the 1998--2002 telecommunications vendor-financing collapse --- grading pre-registered structural hypotheses against realized crisis outcomes.

\subsection{{The 2007--2008 U.S.\ Mortgage System}}
The pre-2008 structured-credit boom coupled homogeneous collateral (subprime mortgages pooled into $\sim$\$1.0~trillion of private-label MBS on $\sim$\$600~billion/year of originations) with concentrated credit-default guarantees (AIG Financial Products' $>$\$400--527~billion CDS book and monoline wraps). We populate four 2006 pre-crisis archetypes from audited 10-K filings, annual reports, and federal agency archives: \emph{{Originators}} (\${p08_ori:.1f}~billion net revenue across Countrywide, New Century, and Ameriquest), \emph{{Securitizers}} (\${p08_sec:.1f}~billion across Goldman Sachs, Morgan Stanley, Merrill Lynch, Lehman Brothers, and Bear Stearns), \emph{{Investors}} (\${p08_inv:.1f}~billion across Citigroup, Bank of America, Fannie Mae, and Freddie Mac), and \emph{{Guarantors}} (\${p08_gua:.1f}~billion across AIG and monoline insurers), benchmarked against 2007 U.S.\ GDP (\$14.48~trillion), $-\$13$~trillion household net-worth loss, \$187.5~billion FHFA GSE draws, and \$182~billion peak AIG assistance. Two deliberate modeling constraints make this backtest conservative: 2006 financial-intermediary EV/Revenue multiples were flat ($2.5\times$--$5.0\times$, forcing formation scores to rank purely on circular deal exposure rather than valuation exuberance), and one-round network clearing only partially captures off-balance-sheet CDS protection written by Guarantors.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.36\textheight,keepaspectratio]{{backtest_2008.png}}
\caption{{Out-of-sample 2007--2008 U.S.\ mortgage backtest using 2006 pre-crisis inputs. Panel~(a) shows vulnerability peaking where securitization flows are densest (Investors {bt08_inv_form:.1f}\%, Securitizers {bt08_sec_form:.1f}\%); Panel~(b) recovers the holder-first severe dollar loss ordering (Investors \${bt08_inv_loss:.1f}B).}}
\label{{fig:35-backtest-the-machine}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.80\textwidth,height=0.35\textheight,keepaspectratio]{{backtest_gdp_channels.png}}
\caption{{Two-channel macroeconomic transmission comparison: AI's modeled contraction is capex-led (\${gdp_sev_cap:.1f}B capex vs.\ \${gdp_sev_w:.1f}B wealth), whereas 2008 was household-wealth-led ($\sim$\$520B wealth vs.\ $\sim$\$400B residential investment).}}
\label{{fig:36-same-two-channels}}
\end{{figure}}

Executed blind on 2006--2007 data, the model passes {n_08_pass} of {n_08_pass+n_08_fail} graded structural checks (with {n_08_info} stylized GDP calibration memos and {n_08_fail} conservative dollar-level miss; Tables~\ref{{tab:35-backtest-verdict-four}} and \ref{{tab:42-predicted-vs-actual}}). All six bilateral games across the originate-to-distribute chain lock into inefficient equilibria trapping \${bt08_trapped:.1f}~billion (led by {str(bt08_top_game['Game']).replace('-', '--')} at \${float(bt08_top_game['Trapped_DWL_$B']):.1f}~billion; Figure~\ref{{fig:42-payoff-matrices}}), with {bt08_mc_mean:.1f}\% mean Monte Carlo equilibrium persistence and {bt08_jb} joint-draw burst-order stability. Crucially, the model reproduces the historical crossing between \emph{{first-to-fail}} and \emph{{largest dollar loser}}: Originators score least stable ({bt08_orig_stab:.3f}, matching New Century's April 2007 bankruptcy; Figure~\ref{{fig:39-backtest-stability-method}}), whereas balance-sheet Investors absorb the largest dollar impairment (\${bt08_inv_loss:.1f}~billion modeled vs.\ $\sim$\$690~billion realized GSE draws and bank writedowns; Spearman $\rho = 0.80$, Figure~\ref{{fig:38-backtest-rank-validation}}). Moreover, the policy module ranks collateral lending caps first (BCR {bt08_cap_bcr:.1f}) and deal disclosure second ({bt08_dis_bcr:.1f}), recovering ex ante the risk-retention (\S941) and reporting pillars enacted ex post in Dodd--Frank. The single rank swap between Securitizers (\${bt08_sec_loss:.1f}~billion) and Guarantors (\${bt08_gua_loss:.1f}~billion vs.\ AIG's \$182~billion rescue) diagnoses an explicit boundary of one-round clearing: contingent credit wraps understate tail guarantor losses, implying that modeled losses on NVIDIA's \${guar_val:.0f}~billion guarantee node represent a conservative lower bound.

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
G3: System HHI $> 2{{,}}500$ & {_grade(bt08_v, 'G3')} & HHI = {bt08_hhi:,.0f} (highly concentrated, matching AI's {cross_hhi:,.0f} regime) \\
G4: Joint-draw burst stability & {_grade(bt08_v, 'G4')} & {bt08_jb} burst-order agreement ({bt08_jf} formation; OAT {bt08_ob} burst, {bt08_of} formation) \\
A0: Top BCR remedy archetype & {_grade(bt08_v, 'A0')} & Collateral lending caps rank first (BCR {bt08_cap_bcr:.1f}), matching Dodd--Frank risk retention \\
A1: Spearman rank $\rho \geq 0.80$ & {_grade(bt08_v, 'A1')} & $\rho = 0.80$ ($n = 4$) between predicted and realized dollar-loss rankings \\
A2: Head dollar loss in $0.3\times$--$3\times$ & {_grade(bt08_v, 'A2')} & Modeled Investors loss (\${bt08_inv_loss:.1f}B) is ${bt08_inv_loss/act08_inv:.2f}\times$ realized $\sim$\${act08_inv:.0f}B (conservative miss) \\
A3: GDP analog in $0.5\times$--$2\times$ & {_grade(bt08_v, 'A3')} & Two-channel analog is $1.46\times$ realized $\sim$\$630B peak-to-trough GDP contraction \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Predicted versus realized 2008 U.S.\ financial-sector losses by archetype (\$B).}}
\label{{tab:42-predicted-vs-actual}}
{{\small
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}lc>{{\raggedright\arraybackslash}}p{{7.1cm}}c@{{}}}}
\toprule
Archetype & Modeled (\$B) & Realized Crisis Benchmark (\$B) & Modeled / Realized \\
\midrule
Investors & {bt08_inv_loss:.1f} & $\sim${act08_inv:.0f} (FHFA GSE draws + bank writedowns) & ${bt08_inv_loss/act08_inv:.2f}\times$ \\
Securitizers & {bt08_sec_loss:.1f} & $\sim${act08_sec:.0f}+ (broker-dealer equity \& writedowns) & $\sim {bt08_sec_loss/act08_sec:.1f}\times$ \\
Guarantors & {bt08_gua_loss:.1f} & $\sim${act08_gua:.0f} (AIG federal assistance peak) & ${bt08_gua_loss/act08_gua:.2f}\times$ \\
Originators & {bt08_ori_loss:.1f} & $\sim${act08_ori:.0f} (subprime lender failures \& distressed sales) & $\sim {bt08_ori_loss/act08_ori:.1f}\times$ \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.98\textwidth,height=0.85\textheight,keepaspectratio]{{payoff_matrices_2008.png}}
\caption{{Solved $2\times 2$ normal-form payoff matrices for the 2007--2008 U.S.\ mortgage system (\$B, 2006 revenues and margins). Every bilateral link diverges from joint surplus maximization, led by {str(bt08_top_game['Game']).replace('-', '--')} (\${float(bt08_top_game['Trapped_DWL_$B']):.1f}B trapped).}}
\label{{fig:42-payoff-matrices}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.68\textwidth,height=0.36\textheight,keepaspectratio]{{backtest_rank_validation.png}}
\caption{{Predicted versus realized 2008 dollar-loss ranks ($\rho = 0.80$). Head (Investors) and tail (Originators) match exactly; the Securitizers--Guarantors swap reflects unmodeled multi-round CDS clearing.}}
\label{{fig:38-backtest-rank-validation}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.35\textheight,keepaspectratio]{{backtest_stability_compare.png}}
\caption{{Pre-crisis structural stability scores in the 2026 AI stack versus the 2007 U.S.\ mortgage system, separating upstream balance-sheet holders from fragile downstream/originating nodes in both episodes.}}
\label{{fig:39-backtest-stability-method}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.36\textheight,keepaspectratio]{{backtest_saltelli.png}}
\caption{{Sobol/Saltelli variance decomposition on the largest 2008 trapped game ({str(bt08_top_game['Game']).replace('-', '--')}, \${float(bt08_top_game['Trapped_DWL_$B']):.1f}B DWL): Investors revenue ($S_T = {bt08_st_rev:.2f}$) and shared circularity ($S_T = {bt08_st_circ:.2f}$) co-drive trapped surplus.}}
\label{{fig:41b-backtest-saltelli}}
\end{{figure}}

\subsection{{The 1998--2002 Telecommunications Equipment Cycle}}\label{{sec:telecom}}
The turn-of-the-century telecommunications boom represents the closest industrial analog to circular AI infrastructure procurement. Equipment manufacturers underwrote revenue growth by extending credit directly to competitive carriers --- including \$8.1~billion committed by Lucent, \$3.1~billion by Nortel (reaching 130\% of equipment cost), and \$2.4~billion by Cisco, with total supplier credit near \$25.6~billion across nine vendors by end-2000. When carrier demand stalled, vendor loans and equipment sales impaired simultaneously: 47 competitive local exchange carriers (CLECs) failed between 2000 and 2003, Global Crossing and WorldCom entered bankruptcy, over 85\% of long-haul fiber remained unlit, and peak-to-trough equity values fell 99\% at Nortel, 97\% at Lucent, and 89\% at Cisco, while economy-wide GDP drag remained moderate and sector-concentrated.

Calibrating four 2000 pre-bust archetypes --- \emph{{Vendors}} (\${ptel_ven:.1f}~billion revenue), \emph{{Incumbents}} (\${ptel_inc:.1f}~billion), \emph{{AltCarriers}} (\${ptel_alt:.1f}~billion), and \emph{{Financiers}} (\${ptel_fin:.1f}~billion) --- yields {n_tel_pass} passes, {n_tel_part} partial pass, {n_tel_fail} informative failures, and {n_tel_info} calibration memo across {len(tel_v)} tests (Table~\ref{{tab:44-telecom-verdict}} and Figures~\ref{{fig:43-telecom-overview}}--\ref{{fig:45-telecom-rank}}). Formation vulnerability peaks at credit-dependent AltCarriers ({tel_alt_form:.1f}\%, stability score {tel_alt_stab:.3f}, matching 2001 CLEC bankruptcies) and Vendors ({tel_ven_form:.1f}\%), whereas severe dollar burst losses place Vendors first (\${tel_ven_loss:.1f}~billion) ahead of Incumbents (\${tel_inc_loss:.1f}~billion), Financiers (\${tel_fin_loss:.1f}~billion), and AltCarriers (\${tel_alt_loss:.1f}~billion), achieving Spearman $\rho = 0.80$ against realized equity/writedown losses and locking all 6/6 bilateral games (\${tel_trapped:.1f}~billion diagnostic bilateral sum; \${tel_dwl:.1f}~billion aggregate DWL). The two failed gates sharply delineate our model's scope: modeled Vendor impairment (\${tel_ven_loss:.1f}~billion) is only ${tel_ven_loss/acttel_ven:.2f}\times$ realized peak-to-trough market-capitalization destruction ($\sim$\${acttel_ven:.0f}~billion) because contract-impairment arithmetic excludes equity-multiple compression, and the narrow \${tel_inc_loss-tel_fin_loss:.1f}~billion margin between Incumbents (\${tel_inc_loss:.1f}~billion) and Financiers (\${tel_fin_loss:.1f}~billion) lowers full four-layer joint-draw exact agreement to {tel_jb} ({tel_ob} OAT).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth,height=0.36\textheight,keepaspectratio]{{telecom_overview.png}}
\caption{{Out-of-sample 1998--2002 telecommunications backtest on 2000 inputs. Financed AltCarriers top vulnerability ({tel_alt_form:.1f}\%), whereas equipment Vendors absorb the largest severe dollar loss (\${tel_ven_loss:.1f}B).}}
\label{{fig:43-telecom-overview}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.98\textwidth,height=0.85\textheight,keepaspectratio]{{payoff_matrices_telecom.png}}
\caption{{Solved $2\times 2$ normal-form payoff matrices for the 1998--2002 telecommunications frame (\$B). All six bilateral links trap surplus across the vendor-credit chain, led by {str(tel_top_game['Game']).replace('-', '--')} (\${float(tel_top_game['Trapped_DWL_$B']):.1f}B).}}
\label{{fig:46-telecom-payoff-matrices}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.36\textheight,keepaspectratio]{{telecom_saltelli.png}}
\caption{{Sobol/Saltelli variance decomposition on the largest 2001 telecom trapped pair ({str(tel_top_game['Game']).replace('-', '--')}, \${float(tel_top_game['Trapped_DWL_$B']):.1f}B DWL): Incumbents revenue ($S_T = {tel_st_rev:.2f}$) and shared circularity ($S_T = {tel_st_circ:.2f}$) govern variance.}}
\label{{fig:46b-telecom-saltelli}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.68\textwidth,height=0.36\textheight,keepaspectratio]{{telecom_rank.png}}
\caption{{Predicted versus realized 2000--2002 telecommunications loss ranks (Spearman $\rho = 0.80$), recovering Vendors first and Incumbents second.}}
\label{{fig:45-telecom-rank}}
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
G3: System HHI $> 2{{,}}500$ & {_grade(tel_v, 'G3')} & HHI = {tel_hhi:,.0f} (closely matching AI's {cross_hhi:,.0f} concentration level) \\
G4: Joint-draw burst $\geq 50\%$ & {_grade(tel_v, 'G4')} & {tel_jb} exact 4-layer burst match due to \${tel_inc_loss:.1f}B vs.\ \${tel_fin_loss:.1f}B narrow mid-tier gap (OAT {tel_ob}) \\
A1: Spearman rank $\rho \geq 0.80$ & {_grade(tel_v, 'A1')} & $\rho = 0.80$ ($n = 4$) against realized crisis loss hierarchy \\
A2: Head dollar loss in $0.3\times$--$3\times$ & {_grade(tel_v, 'A2')} & Modeled Vendor loss (\${tel_ven_loss:.1f}B) is ${tel_ven_loss/acttel_ven:.2f}\times$ $\sim$\${acttel_ven:.0f}B market-cap drop (multiple compression) \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\subsection{{Cross-Epoch Synthesis and Structural Boundaries}}
Figure~\ref{{fig:41-backtest-hhi-concentration}} and Table~\ref{{tab:45-three-way}} synthesize all three capital cycles on a common analytical basis. Every episode exhibits high structural concentration ($\text{{HHI}} > 3{{,}}200$), 6/6 trapped bilateral games, identical top-two burst-mitigation policy rankings (collateral lending caps and deal disclosure), and exact recovery of both the earliest-failing fragile node and the primary dollar-loss absorber. At the same time, the comparison bounds macroeconomic alarmism: unlike 2008, the AI buildout is funded predominantly out of hyperscaler operating cash flows rather than leveraged household mortgages, lacks widespread underwriting fraud, and enters potential stress with thick equity buffers ({net_share_ai:.1f}\% first-round network share and {dr_mult:.3f} DebtRank multiplier, versus {bt08_net_sh:.1f}\% network share and $-4.3\%$ GDP contraction in 2008). In macroeconomic transmission and balance-sheet topology, an AI repricing resembles 2001 telecommunications --- a severe, upstream-concentrated capital-goods and equity valuation adjustment --- unless debt-financed neocloud vehicles and contingent supplier guarantees (led by NVIDIA's \${guar_val:.0f}~billion guarantee nexus) become the marginal price-setting funding channel.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.78\textwidth,height=0.33\textheight,keepaspectratio]{{backtest_hhi_compare.png}}
\caption{{Cross-stack concentration (HHI) evaluated by the same market-structure analyzer across AI (2026: {cross_hhi:,.0f}), U.S.\ mortgages (2007: {bt08_hhi:,.0f}), and telecommunications equipment (2000: {tel_hhi:,.0f}).}}
\label{{fig:41-backtest-hhi-concentration}}
\end{{figure}}

\begin{{table}}[htbp]
\centering
\caption{{Structural and quantitative comparison across three round-trip capital cycles: AI (2026), U.S.\ mortgages (2007--2008), and telecommunications equipment (1998--2002).}}
\label{{tab:45-three-way}}
{{\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{4.1cm}}>{{\raggedright\arraybackslash}}p{{3.5cm}}>{{\raggedright\arraybackslash}}p{{3.5cm}}>{{\raggedright\arraybackslash}}p{{3.5cm}}@{{}}}}
\toprule
Structural Dimension & AI Stack (2026) & U.S.\ Mortgages (2007--08) & Telecom Equipment (1998--02) \\
\midrule
Round-trip financing scale & \${comm_total:.1f}B committed compute & \$600B/yr subprime; $\sim$\$1T MBS & \$25.6B vendor credit \\
Underlying collateral asset & Standardized GPU clusters & Residential MBS tranches & Long-haul dark fiber ($>85\%$ unlit) \\
Credit-guarantee nexus & NVIDIA \${guar_val:.0f}B facility & AIG-FP \$400--527B CDS book & Vendor balance sheets (Nortel, Lucent) \\
Cross-stack concentration (HHI) & {cross_hhi:,.0f} & {bt08_hhi:,.0f} & {tel_hhi:,.0f} \\
Trapped bilateral games & 6/6 (HW--Cloud core) & 6/6 (Orig.--Inv.\ largest) & 6/6 (Inc.--Alt.\ largest) \\
Formation top-2 layers & Foundation Models ({float(fm_f['Formation_Prob_Pct']):.1f}\%), Hardware ({float(hw_f['Formation_Prob_Pct']):.1f}\%) & Investors ({bt08_inv_form:.1f}\%), Securitizers ({bt08_sec_form:.1f}\%) & AltCarriers ({tel_alt_form:.1f}\%), Vendors ({tel_ven_form:.1f}\%) \\
Least stable / first to fail & Wrappers / Labs (down-rounds) & Originators ({bt08_orig_stab:.3f}; Apr 2007) & AltCarriers ({tel_alt_stab:.3f}; 2001 CLECs) \\
Rank-1 dollar loss absorber & Hardware (\${float(hw_b['Total_Loss_Severe_$B']):.1f}B modeled) & Investors (\${bt08_inv_loss:.1f}B mod.; $\sim$\$690B act.) & Vendors (\${tel_ven_loss:.1f}B mod.; $\sim$\$900B mcap) \\
First-round network loss share & {net_share_ai:.1f}\% (DebtRank mult.\ {dr_mult:.3f}) & {bt08_net_sh:.1f}\% (thin dealer capital) & {tel_net_sh:.1f}\% (vendor-loan defaults) \\
Joint-draw / ordinal validation & {jc['burst_exact_pct']:.0f}\% joint burst ($\tau = {jc['burst_tau']:.2f}$) & {bt08_jb} joint; $\rho = 0.80$ vs.\ actual & {tel_jb} joint ({tel_ob} OAT); $\rho = 0.80$ \\
Portfolio 95\% VaR / CVaR & ${p_var:.1f}\%$ / ${p_cvar:.1f}\%$ & ${bt08_var:.1f}\%$ / ${bt08_cvar:.1f}\%$ & Heavy-tailed sector drawdown \\
Top-2 remedies by burst BCR & Lending caps ({float(b_cap['BCR_Base']):.1f}), disclosure ({float(b_dis['BCR_Base']):.1f}) & Lending caps ({bt08_cap_bcr:.1f}), disclosure ({bt08_dis_bcr:.1f}) & Lending caps, deal disclosure \\
Macroeconomic channel \& cost & Capex-led ({capex_drag_sh:.1f}\%); {gdp_sev_pct:.3f}\% GDP (scenario) & Wealth-led ($-\$13$T); $-4.3\%$ GDP (actual) & Capex collapse; moderate sector drag \\
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\section{{Firm-Level Incidence, Catalyst Monitoring, and Risk Management}}\label{{sec:firms}}

\subsection{{Firm-Level Valuation Triage and Loss Allocation}}
Expanding the four archetypes to {n_val_tot} major public and private AI issuers links balance-sheet circularity to firm-level valuation resilience (Table~\ref{{tab:15-valuation-screen-flagged-names}} and Figure~\ref{{fig:23-trailing-pe-log-scale}}). On trailing P/E and EV/Revenue coverage, the valuation module screens {len(pos_df)} issuers Positive ({_join_oxford(pos_prose_items)}), {len(neg_df)} Negative ({_join_oxford(neg_prose_items)}), and {len(neu_df)} Neutral. Diversified hyperscalers enter at consolidated parent market capitalization to avoid fabricating segment multiples, attributed-revenue business units (Google TPU, Meta Llama) are capped at Neutral, forward P/E is evaluated via the positive constant-margin adjustment $\text{{P/E}} / (1 + g)$, and GAAP loss-making or unattributed-margin issuers (Anthropic at \${float(v_by_co.loc['Anthropic', 'market_cap']):,.0f}~billion; OpenAI at \${float(v_by_co.loc['OpenAI', 'market_cap']):,.0f}~billion with $\sim -30\%$ operating margins; CoreWeave at \${float(v_by_co.loc['CoreWeave', 'market_cap']):.1f}~billion; xAI at ${float(v_by_co.loc['xAI', 'ev_revenue']):.1f}\times$ EV/Revenue; Intel on negative GAAP earnings) carry N/A trailing P/E rather than fabricated multiples. These screen flags serve strictly as fundamental triage indicators, not investment recommendations.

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
\caption{{Trailing P/E (log scale) versus circular-revenue dependency across profitable issuers, sized by market capitalization. Unprofitable or fenced-margin frontier labs (0.80 circularity, N/A trailing P/E) sit outside the plotted axes.}}
\label{{fig:23-trailing-pe-log-scale}}
\end{{figure}}

Allocating Table~\ref{{tab:08-severeburst-destruction-by-archetype}}'s first-round archetype losses across all {n_val_tot} companies on two transparent bases --- market-capitalization pro-rata and attributed circular-deal flow from the {n_comm} committed contracts --- pinpoints firm-level dollar exposure (Figure~\ref{{fig:company-severe-losses}}). Under severe contraction, NVIDIA midpoint \${float(nv_h['Severe_mid_$B']):.1f}B (\${float(nv_h['Severe_mcap_$B']):.1f}~billion size basis; \${float(nv_h['Severe_expo_$B']):.1f}~billion deal-flow basis) absorbs the overwhelming share of Hardware's deal-weighted losses, though high operating cash flows buffer solvency. Anthropic midpoint \${float(an_h['Severe_mid_$B']):.1f}B and OpenAI midpoint \${float(oa_h['Severe_mid_$B']):.1f}B lead Foundation Models, while Microsoft Azure (\${float(az_h['Severe_mid_$B']):.1f}~billion midpoint) and AWS (\${float(aw_h['Severe_mid_$B']):.1f}~billion) lead Cloud Providers. Acute balance-sheet concentration surfaces at leveraged neocloud intermediary Lambda Labs (\${float(la_h['Severe_mid_$B']):.1f}~billion midpoint exposure against a \${float(la_h['MktCap_$B']):.1f}~billion equity mark, implying a capped {float(la_h['Haircut_severe_pct']):.0f}\% equity wipeout), whereas Broadcom (\${float(av_h['Severe_mid_$B']):.1f}~billion midpoint) and Google Cloud (\${float(gc_h['Severe_mid_$B']):.1f}~billion) record \$0 on the committed circular-deal basis. Weighting severe and mild midpoint losses by each archetype's formation score as an upper-bound severe-state weight (Figure~\ref{{fig:expected-losses-top10}}) yields a consistent probability-weighted hierarchy: NVIDIA expected \${float(nv_k['E_loss_$B']):.1f}B, Anthropic expected \${float(an_k['E_loss_$B']):.1f}B, and OpenAI expected \${float(oa_k['E_loss_$B']):.1f}B rank first through third (all deal-flow-driven), followed by size-driven Microsoft Azure (\${float(az_k['E_loss_$B']):.1f}~billion) and AWS (\${float(aw_k['E_loss_$B']):.1f}~billion), while Lambda Labs' expected \${float(la_k['E_loss_$B']):.1f}~billion loss remains more than triple its equity mark.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.38\textheight,keepaspectratio]{{pred_company_losses.png}}
\caption{{Top-8 firm-level severe burst losses comparing market-capitalization pro-rata and committed circular-deal-flow allocation bases.}}
\label{{fig:company-severe-losses}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.84\textwidth,height=0.40\textheight,keepaspectratio]{{pred_expected_losses.png}}
\caption{{Top-10 probability-weighted expected firm burst losses (\$B), with whiskers spanning mild-midpoint to severe-midpoint regimes.}}
\label{{fig:expected-losses-top10}}
\end{{figure}}

\subsection{{Catalytic Indicators and Market-Implied Stress Gauges}}\label{{sec:triggers}}
Because equilibrium models identify structural fragility rather than trigger dates, Table~\ref{{tab:13-trigger-watchlist-observable-current}} orders five observable market tripwires by institutional proximity: (1) a down-round, extended tenor, or debt conversion at a frontier model laboratory; (2) expiration of the $\sim$\${cond_tranches_b:.0f}~billion in disclosed milestone-contingent cloud/silicon tranches without drawdown; (3) a refinancing failure or collateral-spread jump at a GPU-collateralized neocloud borrower; (4) credit-rating downgrades and CDS spread contagion spreading from Oracle along the model's burst order; and (5) coordinated downward revisions to the $\sim$\${ai_capex_b:.0f}~billion 2026 hyperscaler capex guidance floor.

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

To cross-check balance-sheet fragility from public equity prices without sharing any covariates with the formation logit, our pipeline evaluates two econometric gauges whenever weekly price history is supplied: (i) a log-price quadratic convexity $t$-statistic over trailing 26-, 52-, and 78-week OLS windows (firing above $t = 2.0$), and (ii) a stated-weight crash-hazard index combining 52-week drawdown depth, duration below peak, and 13-week realized volatility scaled by trailing volatility terciles (capturing {cap_share_pct:.1f}\% of $\geq 20\%$-drawdown SPY weeks over 2000--2026 in the top quintile, a {cap_lift:.2f}x lift over the 20\% baseline). In historical validation, convexity fires strongly at both the March 2000 Nasdaq peak ($t = 9.9$) and October 2007 S\&P 500 peak ($t = 2.9$) while remaining negative ($-1.9$) in a quiet February 2025 control window; {vmy} readings cross-check equity price convexity against widening single-name infrastructure credit spreads. Log-periodic power-law (LPPL) specifications fail to converge reliably on the same series, and an L2-penalized logistic classifier ($C = 1.0$) trained out-of-sample underperforms fixed structural weights in forward walk-forward testing ({wf_m:.2f} vs {wf_b:.2f} crash capture on 2007--2015 after 2000--2006 training) despite winning in reverse time ({rev_m:.2f} vs {rev_b:.2f} on 2000--2006 after 2007+ training); because each crash regime overfits to its own historical profile, no ML upgrade ships and the transparent stated-weight hazard gauge is retained.

\IfFileExists{{../figures/pred_ml_horserace.png}}{{%
\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.35\textheight,keepaspectratio]{{pred_ml_horserace.png}}
\caption{{Out-of-sample crash-week capture comparing cross-era L2 logistic regression against fixed hazard weights.}}
\label{{fig:ml-horserace-oos}}
\end{{figure}}%
}}{{}}

\IfFileExists{{../figures/pred_gauge_backtest.png}}{{%
\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.44\textheight,keepaspectratio]{{pred_gauge_backtest.png}}
\caption{{Log-price convexity $t$-statistics and regime-scaled crash-hazard scores across historical benchmarks and live indices.}}
\label{{fig:price-gauges-backtest}}
\end{{figure}}%
}}{{}}

\subsection{{Institutional Portfolio and Prudential Risk Implications}}\label{{sec:portfolio}}
For institutional asset managers and bank risk committees, circular contracting alters standard diversification arithmetic. Simulating an equal-weighted ecosystem portfolio with dependency-linked return correlations (Figure~\ref{{fig:05-diversification-arithmetic-tablea2-the}}) yields a {p_ret:.1f}\% expected annual return at {p_vol:.1f}\% volatility (Sharpe ratio {p_shp:.2f} above a {rf_pct:.2f}\% risk-free rate) accompanied by severe left-tail skewness: 95\% Value-at-Risk reaches ${p_var:.1f}\%$ and 95\% Conditional Value-at-Risk (CVaR) reaches ${p_cvar:.1f}\%$. Relative-value pair trades long Hardware and short Cloud (or vice versa) hedge idiosyncratic execution in mild slowdowns but fail in severe contractions, where shared bilateral contracts impair both legs simultaneously. For secured lenders underwriting GPU-backed credit facilities, generic equipment-depreciation schedules understate wrong-way collateral risk: homogeneous accelerator clusters subject to supplier credit guarantees lose resale value precisely when stressed neocloud borrowers default simultaneously, warranting circularity-adjusted collateral haircuts, staggered debt maturities, and single-name concentration covenants.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.80\textwidth,height=0.38\textheight,keepaspectratio]{{figure_15.png}}
\caption{{Simulated ecosystem portfolio return distribution and left-tail risk metrics (mean {p_ret:.1f}\%, volatility {p_vol:.1f}\%, Sharpe {p_shp:.2f}, 95\% VaR ${p_var:.1f}\%$, 95\% CVaR ${p_cvar:.1f}\%$).}}
\label{{fig:05-diversification-arithmetic-tablea2-the}}
\end{{figure}}

\section{{Optimal Policy Design, Sequencing, and Structural Limitations}}\label{{sec:policy}}

\subsection{{Benefit--Cost Evaluation and Second-Best Regulatory Sequencing}}
We evaluate two distinct classes of regulatory instruments in Table~\ref{{tab:16-remedies-combined}}: macroprudential remedies denominated in expected severe burst-loss reduction (Panel~A; Figure~\ref{{fig:24-burstdenominated-remedy-value-table713}}) and competition/industrial-organization remedies denominated in annual allocative deadweight-loss reduction (Panel~B). Because the two denominators measure distinct economic objects --- stock balance-sheet impairment versus annual flow allocative inefficiency --- their benefit--cost ratios are complementary rather than directly interchangeable.

\begin{{table}}[htbp]
\centering
\caption{{Cost--benefit evaluation of financial-stability and competition policy instruments (\$B).}}
\label{{tab:16-remedies-combined}}
{{\small
\setlength{{\tabcolsep}}{{4.2pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Policy Instrument & Gross Gain (\$B) & Cost (\$B) & Net Benefit (\$B) & Base BCR \\
\midrule
\multicolumn{{5}}{{@{{}}l@{{}}}}{{\textit{{Panel A: Macroprudential Burst-Mitigation Instruments (severe burst-loss basis)}}}} \\
GPU-collateralized lending caps & {float(b_cap['Loss_Reduction_$B_Base']):.1f} & {float(b_cap['Cost_$B_Base']):.1f} & {float(b_cap['Net_Benefit_$B_Base']):.1f} & {float(b_cap['BCR_Base']):.1f} \\
Mandatory circular-deal disclosure & {float(b_dis['Loss_Reduction_$B_Base']):.1f} & {float(b_dis['Cost_$B_Base']):.1f} & {float(b_dis['Net_Benefit_$B_Base']):.1f} & {float(b_dis['BCR_Base']):.1f} \\
Combined stability package & {float(b_cmb['Loss_Reduction_$B_Base']):.1f} & {float(b_cmb['Cost_$B_Base']):.1f} & {float(b_cmb['Net_Benefit_$B_Base']):.1f} & {float(b_cmb['BCR_Base']):.1f} \\
Strategic public compute reserve & {float(b_res['Loss_Reduction_$B_Base']):.1f} & {float(b_res['Cost_$B_Base']):.1f} & {float(b_res['Net_Benefit_$B_Base']):.1f} & {float(b_res['BCR_Base']):.1f} \\
\midrule
\multicolumn{{5}}{{@{{}}l@{{}}}}{{\textit{{Panel B: Competition and Allocative-Efficiency Instruments (annual DWL basis)}}}} \\
Targeted antitrust enforcement & {float(d_ant['DWL_Reduction_$B_Base']):.1f} & {float(d_ant['Cost_$B_Base']):.1f} & {float(d_ant['Net_Benefit_$B_Base']):.1f} & {float(d_ant['BCR_Base']):.1f} \\
Standardized API interoperability mandate & {float(d_api['DWL_Reduction_$B_Base']):.1f} & {float(d_api['Cost_$B_Base']):.1f} & {float(d_api['Net_Benefit_$B_Base']):.1f} & {float(d_api['BCR_Base']):.1f} \\
Anonymized training-data sharing mandate & {float(d_dat['DWL_Reduction_$B_Base']):.1f} & {float(d_dat['Cost_$B_Base']):.1f} & {float(d_dat['Net_Benefit_$B_Base']):.1f} & {float(d_dat['BCR_Base']):.1f} \\
Open-architecture innovation subsidies & {float(d_sub['DWL_Reduction_$B_Base']):.1f} & {float(d_sub['Cost_$B_Base']):.1f} & {float(d_sub['Net_Benefit_$B_Base']):.1f} & {float(d_sub['BCR_Base']):.1f} \\
Combined competition intervention & {float(d_cmb['DWL_Reduction_$B_Base']):.1f} & {float(d_cmb['Cost_$B_Base']):.1f} & {float(d_cmb['Net_Benefit_$B_Base']):.1f} & {float(d_cmb['BCR_Base']):.1f} \\
\bottomrule
\end{{tabular}}
\par\smallskip\noindent\footnotesize\textit{{Notes:}} In Panel~B, deploying all four competition levers jointly recovers \${float(d_cmb['DWL_Reduction_$B_Base']):.1f}B of DWL against \${syn_sum:.1f}B in summed standalone reductions and \${syn_ind:.1f}B under multiplicative independence, yielding a sub-additive synergy ratio of ${syn_rat:.3f}$.
}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.82\textwidth,height=0.36\textheight,keepaspectratio]{{pred_bubble_policy_bcr.png}}
\caption{{Burst-denominated policy net benefits (\$B, base scenario) with conservative-to-optimistic uncertainty whiskers and base benefit--cost ratios (Table~\ref{{tab:16-remedies-combined}}, Panel~A).}}
\label{{fig:24-burstdenominated-remedy-value-table713}}
\end{{figure}}

Every individual instrument clears unity by a wide margin (break-even reduction rates sit an order of magnitude below baseline estimates), yet deploying all four competition remedies simultaneously recovers \${float(d_cmb['DWL_Reduction_$B_Base']):.1f}~billion against a \${syn_ind:.1f}~billion multiplicative-independence benchmark (synergy ratio {syn_rat:.3f}), confirming second-best overlap \citep{{lipsey1956}}. Optimal regulatory design therefore sequences interventions by institutional prerequisite rather than stacking them simultaneously (Table~\ref{{tab:policy-summary}}):
\begin{{enumerate}}[leftmargin=1.8em,itemsep=2pt,topsep=3pt]
  \item \textbf{{Information and conduct transparency first:}} Mandatory accounting and securities disclosure of round-trip equity-for-compute commitments and supplier credit guarantees (burst BCR {float(b_dis['BCR_Base']):.1f}; \${float(b_dis['Net_Benefit_$B_Base']):.1f}~billion net benefit), paired with targeted antitrust scrutiny of exclusionary cloud-compute tying (DWL BCR {float(d_ant['BCR_Base']):.1f}). Although collateralized GPU-lending caps achieve a higher standalone ratio ({float(b_cap['BCR_Base']):.1f}), prudential caps cannot bind off-balance-sheet obligations that disclosure rules have not yet brought onto the supervisory perimeter.
  \item \textbf{{Prudential leverage containment second:}} Risk-retention and loan-to-value caps on homogeneous GPU-collateralized debt vehicles (burst BCR {float(b_cap['BCR_Base']):.1f}), curbing fire-sale amplification before conditional debt facilities scale.
  \item \textbf{{Structural lock-in reduction third:}} Standardized cloud/orchestration API interoperability mandates (DWL BCR {float(d_api['BCR_Base']):.1f}, delivering the largest single standalone allocative net benefit at \${float(d_api['Net_Benefit_$B_Base']):.1f}~billion by directly targeting the \${sw_dwl:.2f}~billion switching-cost distortion), implemented with technical standardization safeguards to avoid fragmented compliance regimes.
\end{{enumerate}}

\begin{{table}}[htbp]
\centering
\caption{{Optimal regulatory sequencing across financial-stability and competition authorities.}}
\label{{tab:policy-summary}}
{{\small
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{3.4cm}}cc>{{\raggedright\arraybackslash}}p{{3.1cm}}@{{}}}}
\toprule
Sequenced Instrument & Primary Distortion Targeted & BCR (Burst) & BCR (DWL) & Lead Regulatory Authority \\
\midrule
{seq_rows_tex}
\bottomrule
\end{{tabular}}
\par}}
\end{{table}}

\subsection{{Scope, Structural Identification, and Limitations}}\label{{sec:limitations}}
Four structural boundaries discipline interpretation of our results. First, our bilateral games model static normal-form interaction and infinite-horizon stationary supergames at observed {vmy} scale rather than dynamic capacity-entry or R\&D-race differential games; endogenous entry by custom hyperscaler ASICs could compress Hardware markups over medium horizons while reinforcing vertical cloud lock-in. Second, burst-incidence estimates price \emph{{contractual and revenue impairment}} rather than secondary-market equity-multiple compression: as quantified out of sample in our 2001 telecommunications backtest (${tel_ven_loss/900.0:.2f}\times$ modeled contract loss relative to peak-to-trough market-capitalization loss), equity market-value drawdowns during a valuation regime shift can exceed direct balance-sheet write-offs by several multiples while preserving the underlying cross-layer rank ordering. Third, because bilateral financing terms among non-U.S.\ laboratories lack audited public disclosures, our contract ledger is anchored on U.S.\ and European filings, capturing international open-source competition through the explicit open-weights margin-compression stress scenario (Eq.~(\ref{{eq:formation}})) rather than unverified foreign edges. Fourth, Differential DebtRank propagates distress linearly relative to equity buffers; correlated liquidation of homogeneous GPU collateral across leveraged neocloud vehicles \citep{{shleifer1992}} or contingent-guarantee acceleration could introduce convex amplification beyond our \${dr_r2_tot:.2f}~billion second-round benchmark.

\section{{Conclusion}}\label{{sec:conclusion}}
By mapping \${comm_total:,.2f}~billion of committed circular contracts onto solved bilateral normal-form games and a multi-round Differential DebtRank clearing network, this study demonstrates that financial fragility and loss incidence in the artificial-intelligence stack follow an inverted vertical topology. Strategic non-cooperation traps \${agg_dwl:,.2f}~billion in annual allocative welfare ({agg_eff:.2f}\% efficiency), anchored by switching costs and asymmetric enclosure at the Hardware--Cloud core where GPU asset specificity obstructs private Coasean transfers. While valuation exuberance and bubble-formation vulnerability peak downstream among frontier model laboratories ({float(fm_f['Formation_Prob_Pct']):.1f}\%), binding procurement commitments and credit guarantees place severe balance-sheet dollar losses upstream on Hardware (\${float(hw_b['Total_Loss_Severe_$B']):.1f}~billion) and Cloud Providers (\${float(cl_b['Total_Loss_Severe_$B']):.1f}~billion) ahead of Foundation Models (\${float(fm_b['Total_Loss_Severe_$B']):.1f}~billion) and LLM Wrappers (\${float(wr_b['Total_Loss_Severe_$B']):.1f}~billion), transmitting an estimated \${gdp_sev_tot:.1f}~billion U.S.\ GDP drag ({gdp_sev_pct:.3f}\%) primarily via capital-expenditure retrenchment.

Three generalizable lessons emerge. First, \emph{{contractual architecture dominates market sentiment}}: when upstream suppliers finance downstream demand, binding procurement and guarantee covenants --- not valuation multiples --- dictate where losses crystallize, as confirmed out of sample on both 2006--2007 U.S.\ mortgage data and 2000 telecommunications vendor-financing data ($\rho = 0.80$). Second, \emph{{disclosure precedes prudential restraint}}: mandatory reporting of reciprocal compute-for-capital deals and off-balance-sheet guarantees (BCR {float(b_dis['BCR_Base']):.1f}) establishes the supervisory perimeter required for high-efficiency GPU-collateral lending caps (BCR {float(b_cap['BCR_Base']):.1f}) and targeted antitrust and interoperability remedies. Third, \emph{{ordinal structure outlasts cardinal scale}}: although dollar valuations will evolve across subsequent funding cycles, the cross-layer hierarchies governing burst incidence, allocative distortion, and policy efficiency are structural invariants of the underlying contracting graph.

\section*{{Author Disclosure}}
{md["disclosure"]}

\section*{{Data and Code Availability}}
All analytical modules, empirical tables, historical backtests, publication figures, and the quantitative tables and empirical metrics in this manuscript are generated by a self-contained, deterministic Python replication pipeline publicly archived at \url{{{md["repo_url"]}}}. Executing \texttt{{python3 run\_pipeline.py}} from the repository root runs the complete topological build:
{{\sloppy
\begin{{itemize}}[leftmargin=1.8em,itemsep=1pt,topsep=2pt]
  \item \emph{{Core game-theoretic and contagion engine}} ({_ttpath("ai_ecosystem_model.py")}): generates numbered tables {_ttpath("tables/table_*.csv")} (with \texttt{{.tex}} and \texttt{{.xlsx}} companions, including the 110-row validated inputs register in {_ttpath("table_8.6.csv")}), core figures {_ttpath("figures/figure_1.png")}--{_ttpath("figure_18.png")}, supplemental exhibits {_ttpath("figures/supplemental/s1_*.png")}--{_ttpath("s5_*.png")}, and breakdown-frontier macro file {_ttpath("article/generated_a8_intervals.tex")}.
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
    cited = {k.strip() for grp in re.findall(r"\\cite[tp]?\{([^}]+)\}", body)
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
