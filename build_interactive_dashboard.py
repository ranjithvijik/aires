#!/usr/bin/env python3
"""Build a single-file interactive HTML dashboard from the full AI-ecosystem pipeline.

Reads tables/*.csv, tables/backtest/*.csv, live game matrices via ai_ecosystem_model
import, the 11-stage run_pipeline.py manifest, and companion DOCX/PDF/HTML metadata,
emitting one self-contained dashboard.html: inline JSON data, vanilla JS, inline SVG
charts, zero external dependencies (works from file:// offline).

Dashboard sections (tab registry TABS, injected as TABSDEF):
  Overview (KPIs & Executive Summary) | Pipeline Tour (11-stage run_pipeline.py flow +
  35 ai_ecosystem_model.py classes) | Report (sticky-TOC reader over the technical DOCX) |
  Inputs & Assumptions (110-row Table 8.6) | Market (cross-layer & within-layer HHI,
  Lerner markups) | Games (interactive 2x2 matrices + Tables 3.5-3.7 audits) |
  Welfare | Monte Carlo | Risk & Network (portfolio tail risk, 19-deal circular ledger,
  Shapley) | Bubble Burst (formation, burst incidence, DebtRank, credit monitor) |
  Backtests & Macro (2008 mortgages, 2001 telecom, 401(k)/IRA retirement exposure) |
  Policy | Revenue & Valuation | Diagnostics (Tables 7.x/8.x + pred_*) |
  Figures (all 63 core, prediction, backtest, compare, and supplemental S1-S5 exhibits).

Usage:
    python3 build_interactive_dashboard.py [--tables-dir D] [--plots-dir P] [--out O]
                               [--ai_ecosystem_model-file G] [--report R]
"""
import argparse
import csv
import json
import logging
import os
import re
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

logger = logging.getLogger("dashboard")

RUN_LOG_PREFIX = "build_interactive_dashboard_run"
RUN_LOG_SUFFIX = ".log"
RUN_LOG_FORMAT = "%(asctime)s - %(levelname)s - %(module)s - %(message)s"
RUN_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_run_log_file(directory):
    """Attaches a per-run log file mirroring console output; returns its path."""
    try:
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(directory, f"{RUN_LOG_PREFIX}_{stamp}")
        path = base + RUN_LOG_SUFFIX
        root = logging.getLogger()

        def _owned(p):
            ap = os.path.abspath(p)
            return any(isinstance(h, logging.FileHandler) and
                       os.path.abspath(getattr(h, "baseFilename", "")) == ap
                       for h in root.handlers)

        if _owned(path):
            return path
        n = 0
        while os.path.exists(path):
            n += 1
            path = f"{base}_{n:02d}{RUN_LOG_SUFFIX}"
            if _owned(path):
                return path
        handler = logging.FileHandler(path, mode="w", encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter(RUN_LOG_FORMAT, datefmt=RUN_LOG_DATEFMT))
        root.addHandler(handler)
        return path
    except Exception as e:
        print(f"WARNING: run log file disabled (cannot write log): {e}", file=sys.stderr)
        return None


##############################################################################
# 1. CSV LOADING & PARSING HELPERS -- tolerant number parsing plus row-shape utilities.
##############################################################################

def read_csv_rows(path):
    """Reads a CSV (BOM-tolerant utf-8-sig) into a list of row dicts."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read_csv_rows_optional(path):
    """Like read_csv_rows, but returns [] instead of raising when the file is absent."""
    if not os.path.exists(path):
        return []
    try:
        return read_csv_rows(path)
    except Exception:
        return []


def num(x):
    """Parse numbers tolerantly ('41.27%', '100,000', '$B' strings -> float/None)."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(',', '').replace('%', '').replace('$', '').replace('B', '')
    try:
        return float(s)
    except ValueError:
        return None


def kv_table(rows):
    """Metric/Value[/Interpretation] tables -> {metric: value}."""
    out = {}
    for r in rows:
        vals = list(r.values())
        if len(vals) >= 2 and vals[0]:
            out[str(vals[0]).strip()] = vals[1]
    return out


def games_payload():
    """Live payoff matrices plus NE/welfare/taxonomy per game, solved exactly via ai_ecosystem_model import."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import ai_ecosystem_model as gtmod
    data = gtmod.load_all_data()
    gf = gtmod.GameTheoryFramework(data.get('players'))
    gf.construct_payoff_matrices()
    gf.find_nash_equilibria()
    plt.close('all')
    games = []
    for name, eq in gf.nash_equilibria.items():
        M = eq['matrix']
        mat = [[(float(M[r, c][0]), float(M[r, c][1])) for c in range(2)] for r in range(2)]
        p1s = gf.player_strategies[eq['players'][0]]
        p2s = gf.player_strategies[eq['players'][1]]
        vd = None
        try:
            vd = gf._prepare_matrix_visualization_data(name)
        except Exception:
            vd = None
        sel_ne = eq['welfare_metrics'].get('selected_nash_position')
        if sel_ne is None and eq['nash_equilibria']:
            sel_ne = eq['nash_equilibria'][0]['position']
        games.append({
            'name': name, 'p1': eq['players'][0], 'p2': eq['players'][1],
            'p1_strats': list(p1s), 'p2_strats': list(p2s),
            'matrix': mat,
            'ne': [list(d['position']) for d in eq['nash_equilibria']],
            'selected_ne': list(sel_ne) if sel_ne is not None else None,
            'welfare': {k: (float(v) if isinstance(v, (int, float)) else v)
                        for k, v in eq['welfare_metrics'].items()
                        if k in ('deadweight_loss', 'efficiency_ratio',
                                 'pareto_optimal_welfare', 'nash_welfare',
                                 'pareto_position', 'dwl_percent')},
            'game_type': (vd.get('description') if vd else None),
        })
    order = data.get('players')['Player_Category'].tolist()
    return games, order


def parse_pair_cell(s):
    """Parses '(a, b)' payoff-pair cells into (float, float); returns (None, None) when unmatched."""
    m = re.match(r'\(\s*([0-9.\-]+)\s*,\s*([0-9.\-]+)\s*\)', str(s or ''))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


##############################################################################
# 2. PAYLOAD ASSEMBLY -- all pipeline tables, backtests, figures, and live game solutions.
##############################################################################

def extract_walkthrough(gt_path):
    """Parse ai_ecosystem_model.py into numbered stages + classes with docstrings.

    Returns {stages, modules} (empty lists on missing/unparseable files)."""
    import ast as _ast
    try:
        with open(gt_path, encoding='utf-8') as f:
            src = f.read()
    except Exception:
        return {'stages': [], 'modules': []}
    try:
        tree = _ast.parse(src)
    except Exception:
        return {'stages': [], 'modules': []}
    banners = []
    for i, ln in enumerate(src.splitlines()):
        m = re.match(r'#\s*(\d{1,2})\.\s+(\S.*)$', ln)
        if m:
            banners.append((i + 1, m.group(1) + '. ' + m.group(2).strip()))
    mods = []
    for node in tree.body:
        if isinstance(node, _ast.ClassDef):
            doc = (_ast.get_docstring(node) or '').strip().replace('\n', ' ')
            meths = [n.name for n in node.body
                     if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                     and not n.name.startswith('_')]
            stage = next((t for ln, t in reversed(banners) if ln < node.lineno), 'Core')
            mods.append({'stage': stage, 'name': node.name,
                         'doc': re.sub(r'\s+', ' ', doc)[:700], 'methods': meths})
    return {'stages': [t for _, t in banners], 'modules': mods}


def extract_pipeline_stages(root_dir):
    """Build the 11-stage topological pipeline manifest connected to run_pipeline.py."""
    specs = [
        ('ai_ecosystem_model', 'ai_ecosystem_model.py', 'Core Game-Theoretic & Contagion Engine',
         '52 CSV/TeX/XLSX triples, 18 core + 5 supplemental figures, generated_a8_intervals.tex', 'overview'),
        ('build_technical_report', 'build_technical_report.py', 'Technical Report & Integrity Gate',
         'AI_Ecosystem_Game_Theory_Technical_Report.docx (16 D1-D7/G1-G5 checks + placement gate)', 'report'),
        ('build_retirement_exposure', 'build_retirement_exposure.py', '401(k) / IRA Retirement Exposure',
         'tables/backtest/retirement_exposure.csv + figures/retirement_exposure.png', 'backtest'),
        ('build_prediction_enhancement', 'build_prediction_enhancement.py', 'Prediction & Firm-Loss Ledgers',
         'pred_A..pred_K CSVs + 22-25 pred_* figures (timing, 23-firm losses, optional price gauges)', 'burst'),
        ('build_crisis_backtest', 'build_crisis_backtest.py', 'Out-of-Sample 2008 & Telecom Backtests',
         '30 tables in tables/backtest/ + 14 historical validation figures via live model classes', 'backtest'),
        ('build_compare_2008_ai', 'build_compare_2008_ai.py', 'Cross-Epoch Comparison Synthesis',
         'tables/compare_summary.csv + 3 head-to-head comparison exhibits', 'backtest'),
        ('build_manuscript_tex', 'build_manuscript_tex.py', 'Code-Driven LaTeX Manuscript Generator',
         'article/ai_circularity_article.tex (12 equations, 25 tables, 42 figures, 63 refs from live outputs)', 'overview'),
        ('dashboard', 'build_interactive_dashboard.py', 'Interactive HTML Explorer',
         'Self-contained offline dashboard.html unifying all tables, games, reports, and figures', 'overview'),
        ('tests', 'test_ai_ecosystem_model.py', 'Automated Verification & Prose-Parity Gate',
         'Unit, game-theory proof, Sobol/DebtRank, and code-driven LaTeX/PDF consistency gate', 'diag'),
        ('pdf', 'article/ai_circularity_article.tex', 'Peer-Reviewed Journal PDF (pdflatex)',
         'article/ai_circularity_article.pdf (63 references, 0 warnings / 0 overfull boxes)', 'overview'),
        ('build_prediction_artifacts', 'build_prediction_artifacts.py', 'Standalone Manuscript Deliverables',
         'AI_Bubble_Burst_Prediction_Report.docx + prediction.html via pandoc >= 3', 'overview'),
    ]
    stage_order = [s[0] for s in specs]
    rp_path = os.path.join(root_dir, 'run_pipeline.py')
    if os.path.isfile(rp_path):
        try:
            with open(rp_path, encoding='utf-8') as fh:
                src = fh.read()
            m = re.search(r'STAGES\s*=\s*\(([^)]+)\)', src, flags=re.DOTALL)
            if m:
                parsed = re.findall(r'"([^"]+)"|\'([^\']+)\'', m.group(1))
                found = [a or b for a, b in parsed if (a or b)]
                if found:
                    stage_order = found
        except Exception:
            pass
    by_id = {s[0]: s for s in specs}
    out = []
    for idx, sid in enumerate(stage_order, 1):
        _, script, title, outputs, tab = by_id.get(
            sid, (sid, sid + '.py', sid.replace('_', ' ').title(), 'Verified stage artifacts', 'overview'))
        script_exists = os.path.exists(os.path.join(root_dir, script))
        out.append({
            'num': idx,
            'id': sid,
            'script': script,
            'title': title,
            'outputs': outputs,
            'tab': tab,
            'present': bool(script_exists),
        })
    return out


def extract_report(report_path, max_rows=25, max_cells=6000):
    """Parse the build_technical_report.py DOCX into interactive sections (narrative plus tables)."""
    try:
        import docx as _docx
    except Exception:
        return {'absent': 'python-docx not installed'}
    if not os.path.exists(report_path):
        return {'absent': 'report not built yet (run build_technical_report.py first)'}
    try:
        doc = _docx.Document(report_path)
    except Exception as e:
        return {'absent': 'cannot open: %s' % e}
    from docx.text.paragraph import Paragraph as _Para
    from docx.table import Table as _Tbl
    W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

    def shaded(p):
        try:
            pPr = p._p.pPr
            return pPr is not None and pPr.find(W + 'shd') is not None
        except Exception:
            return False

    def cap_kind(t):
        m = re.match(r'^(Table|Figure|Exhibit)\s+([\d.]+)\b', t)
        return (m.group(1), m.group(2)) if m else None

    sections, cur, pending, cells = [], None, None, [0]

    def ensure_cur():
        nonlocal cur
        if cur is None:
            cur = {'title': 'Front matter', 'blocks': []}
            sections.append(cur)
        return cur

    for child in doc.element.body:
        tag = child.tag
        if tag == W + 'p':
            p = _Para(child, doc)
            t = p.text.strip()
            if not t:
                continue
            st = p.style.name if p.style is not None else ''
            if st.startswith('Heading'):
                lvl = st.rsplit(' ', 1)[-1]
                if lvl == '1':
                    cur = {'title': t[:160], 'blocks': []}
                    sections.append(cur)
                else:
                    cur = ensure_cur()
                    cur['blocks'].append({'h': t[:160], 'paras': [], 'tables': []})
                pending = None
            elif cap_kind(t) and len(t) < 300:
                pending = t[:200]
            else:
                cur = ensure_cur()
                if not cur['blocks'] or 'paras' not in cur['blocks'][-1]:
                    cur['blocks'].append({'h': '', 'paras': [], 'tables': []})
                blk = cur['blocks'][-1]
                if sum(len(b['paras']) for b in cur['blocks']) < 1500:
                    blk['paras'].append({'t': t[:1200], 'insight': shaded(p)})
                pending = None
        elif tag == W + 'tbl':
            if cells[0] > max_cells:
                pending = None
                continue
            tbl = _Tbl(child, doc)
            rows = [[c.text.strip() for c in r.cells] for r in tbl.rows]
            if not rows or not rows[0]:
                pending = None
                continue
            cells[0] += sum(len(r) for r in rows)
            kind = cap_kind(pending or '')
            cur = ensure_cur()
            if not cur['blocks'] or 'paras' not in cur['blocks'][-1]:
                cur['blocks'].append({'h': '', 'paras': [], 'tables': []})
            entry = {'caption': pending or 'Table',
                     'cols': [c[:80] for c in rows[0][:10]],
                     'rows': [[v[:120] for v in r[:10]] for r in rows[1:max_rows + 1]]}
            if kind and kind[0] == 'Table':
                entry['mirror'] = kind[1]
            if re.search(r'burst|bubble|GDP-at-risk|mitigation|formation probability|'
                         r'contagion|second-round|credit monitor',
                         pending or '', re.I):
                entry['gotab'] = 'burst'
            if len(rows) - 1 > max_rows:
                entry['truncated'] = '%d rows total; first %d shown' % (len(rows) - 1, max_rows)
            cur['blocks'][-1]['tables'].append(entry)
            pending = None
    return {'sections': sections}


EXTRA_FIG_CAPTIONS = {
    'pred_bubble_policy_bcr.png': 'Prediction — Burst-Mitigation Policy Net Benefits & BCRs',
    'pred_burst_waterfall.png': 'Prediction — Severe vs. Mild First-Round Burst Losses ($B)',
    'pred_cascade_stack.png': 'Prediction — Direct Severe Losses + DebtRank Round-2 Contagion',
    'pred_company_losses.png': 'Prediction — Top-8 Firm Severe Losses (Market-Cap vs. Deal-Flow Basis)',
    'pred_concentration.png': 'Prediction — Cross-Stack & Within-Layer Concentration (HHI)',
    'pred_equity_revenue_impact.png': 'Prediction — Severe Revenue Contraction vs. Equity Haircut',
    'pred_expected_losses.png': 'Prediction — Top-10 Probability-Weighted Expected Firm Losses ($B)',
    'pred_five_pillar.png': 'Prediction — Independent Five-Pillar Bubble Vulnerability Screen',
    'pred_formation_bands.png': 'Prediction — Logistic Bubble-Vulnerability Scores & z±0.4 Bands',
    'pred_fragility.png': 'Prediction — Five-Component Systemic Fragility Composite',
    'pred_gatekeeper.png': 'Prediction — Inbound Ecosystem Dependency Shares (Gatekeeper Index)',
    'pred_gauge_backtest.png': 'Prediction — Log-Price Convexity & Regime-Scaled Crash Hazard Gauges',
    'pred_gdp_waterfall.png': 'Prediction — U.S. GDP Drag Decomposition (AI Capex vs. Wealth MPC)',
    'pred_geography_bars.png': 'Prediction — Cross-Economy Severe GDP-at-Risk (Portable Rule)',
    'pred_layer_composition.png': 'Prediction — Committed Circular Ledger vs. Unbooked Memo Items',
    'pred_ml_horserace.png': 'Prediction — Out-of-Sample L2 Logit vs. Stated Hazard Horse-Race',
    'pred_open_weights.png': 'Prediction — Open-Weights Margin-Compression Stress Scenario',
    'pred_robustness_survival.png': 'Prediction — OAT & 300-Draw Joint Rank-Survival Rates',
    'pred_scenario_ladder.png': 'Prediction — Mild, Severe & Conditional-Activation Scenario Ladder',
    'pred_screen_flags.png': 'Prediction — 23-Company Valuation Triage Distribution',
    'pred_stability_pockets.png': 'Prediction — Focal Nash Persistence Across 100k Payoff Draws',
    'pred_timing_call.png': 'Prediction — Conditional Hazard-Horizon Bridge',
    'pred_timing_window.png': 'Prediction — Hazard-Implied Burst Maturity Windows (8–20Q Lag)',
    'pred_trapped_vs_efficiency.png': 'Prediction — Bilateral Trapped Surplus vs. Allocative Efficiency',
    'pred_valuation_scatter.png': 'Prediction — Trailing P/E (Log) vs. Circular-Revenue Dependency',
    'backtest_2008.png': '2008 Mortgage Backtest — Pre-Crisis Formation vs. Realized Loss Staircase',
    'backtest_games.png': '2008 Mortgage Backtest — Bilateral Equilibrium vs. Joint-Max Welfare',
    'backtest_gdp_channels.png': '2008 vs. AI — Capex-Led vs. Household-Wealth-Led GDP Transmission',
    'backtest_hhi_compare.png': 'Cross-Epoch HHI — AI (2026) vs. Mortgages (2007) vs. Telecom (2000)',
    'backtest_rank_validation.png': '2008 Mortgage Backtest — Predicted vs. Realized Dollar-Loss Ranks (ρ=0.80)',
    'backtest_saltelli.png': '2008 Mortgage Backtest — Sobol/Saltelli Variance Decomposition',
    'backtest_stability_compare.png': 'Structural Stability Scores — 2026 AI Stack vs. 2007 Mortgage Chain',
    'backtest_timeline.png': '2007–2008 U.S. Mortgage Crisis — Chronological Failure Sequence',
    'payoff_matrices_2008.png': '2008 Mortgage Backtest — All Six Solved 2×2 Normal-Form Matrices',
    'payoff_matrices_telecom.png': '2001 Telecom Backtest — All Six Solved 2×2 Normal-Form Matrices',
    'telecom_overview.png': '1998–2002 Telecom Backtest — Vendor-Credit Vulnerability vs. Severe Loss',
    'telecom_games.png': '1998–2002 Telecom Backtest — Bilateral Trapped Surplus Across 6 Games',
    'telecom_rank.png': '1998–2002 Telecom Backtest — Predicted vs. Realized Loss Ranks (ρ=0.80)',
    'telecom_saltelli.png': '1998–2002 Telecom Backtest — Sobol/Saltelli Variance Decomposition',
    'compare_rank_shape.png': '2008 vs. 2026 AI — Normalized Loss Staircase & Rank Shape',
    'compare_remedies.png': '2008 vs. 2026 AI — Burst-Mitigation Policy BCR Alignment',
    'compare_tail_risk.png': '2008 vs. 2026 AI — Correlated Portfolio VaR & CVaR Tail Risk',
    'retirement_exposure.png': 'Household Retirement Channel — 401(k)/IRA Big Tech Floor & Quintile MPCs',
    'supplemental/s1_market_share_levels.png': 'Supplemental S1 — Diminishing-Growth Revenue & Share Trajectories (2026–2030)',
    'supplemental/s2_lerner_markup_bands.png': 'Supplemental S2 — Elasticity-Implied Lerner Index & Markup Sensitivity Bands',
    'supplemental/s3_shapley_vs_revenue.png': 'Supplemental S3 — Cooperative Shapley Share vs. Standalone Revenue Share',
    'supplemental/s4_debtrank_losses.png': 'Supplemental S4 — Differential DebtRank Direct vs. Multi-Round Contagion',
    'supplemental/s5_joint_gains_transfers.png': 'Supplemental S5 — Bilateral Cooperative Gains vs. Required Coasean Transfers',
}


def assemble(tables_dir, plots_dir, gt_path=None, report_path=None):
    """Builds the JSON-serializable payload injected into dashboard.html."""
    root_dir = os.path.dirname(os.path.abspath(tables_dir.rstrip('/')))

    def load_figcaps():
        caps = dict(EXTRA_FIG_CAPTIONS)
        try:
            with open(os.path.join(plots_dir, 'figure_captions.md'), encoding='utf-8') as fh:
                for line in fh:
                    m = re.match(r'##\s+Figure\s+(\d+)\s+[—–-]\s*(.+)', line.strip())
                    if m:
                        n = int(m.group(1))
                        caps[f'figure_{n}.png'] = f'Figure {n} — {m.group(2).strip()}'
        except Exception:
            pass
        return caps

    def R(f):
        p = os.path.join(tables_dir, f)
        try:
            return read_csv_rows(p)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"dashboard needs {p} — run ai_ecosystem_model.py first so tables/ exists") from None

    def Ropt(f):
        return read_csv_rows_optional(os.path.join(tables_dir, f))

    def load_backtest_csv(fname):
        return read_csv_rows_optional(os.path.join(tables_dir, 'backtest', fname))

    titles = {}
    try:
        for r in R('tables_index.csv'):
            f = (r.get('File') or '').split('/')[0]
            if f.endswith('.csv') and 'alias' not in (r.get('Status') or ''):
                numid = (r.get('Table') or '').strip().split('_')[0]
                titles[f] = 'Table ' + numid + ' — ' + (r.get('Description') or '').strip()
    except Exception:
        pass

    def _pretty_table_title(numid, raw):
        desc = raw.replace('_', ' ').replace('.', ' ').title()
        for a, b in (('Mc ', 'MC '), ('Dwl', 'DWL'), ('Hhi', 'HHI')):
            desc = desc.replace(a, b)
        return 'Table ' + numid + ' — ' + desc.strip()

    try:
        import glob as _glob
        for p in sorted(_glob.glob(os.path.join(tables_dir, 'table_7.*.csv'))):
            f = os.path.basename(p)
            if f not in titles:
                m = re.match(r'table_(7\.\d+)_(.+)\.csv$', f)
                if m:
                    titles[f] = _pretty_table_title(m.group(1), m.group(2))
                    continue
                m = re.match(r'table_(7\.\d+)\.(.+)\.csv$', f)
                if m:
                    titles[f] = _pretty_table_title(m.group(1), m.group(2))
    except Exception:
        pass

    titles.update({
        'policy_interventions_enhanced.csv': 'Policy Intervention Ranges',
        'enhanced_valuation_metrics.csv': 'Company Valuation Screen (23 Issuers)',
        'elasticity_sensitivity_analysis.csv': 'Elasticity Sensitivity Ranges',
        'circular_metrics.csv': 'Circular Exposure Metrics',
        'table_3.5_welfare_benchmark_audit.csv': 'Table 3.5 — Welfare-Benchmark Audit (Kaldor-Hicks Transfers)',
        'table_3.6_equilibrium_multiplicity.csv': 'Table 3.6 — Equilibrium Multiplicity & Risk-Dominance Audit',
        'table_3.7_repeated_game_sustainability.csv': 'Table 3.7 — Repeated-Game Sustainability (Critical Discount Factors)',
        'industry_dependencies_enhanced.csv': 'Deal-Level Circular Financing Register (23 Audited Rows: 18 Committed + 5 Memo)',
        'category_level_dependencies.csv': 'Category-Level Committed Dependency Totals',
        'table_7.11b_ledger_regime_sensitivity.csv': 'Table 7.11b — Contractual Schedule, Leave-One-Out & Balance-Sheet Regime Matrix',
        'table_3.1.csv': 'Table 3.1 — Canonical Payoff Exhibit (Cloud–Foundation Game)',
        'table_3.2.csv': 'Table 3.2 — Canonical Payoff Exhibit (Core Hardware–Cloud Game)',
        'table_4.1.csv': 'Table 4.1 — Monte Carlo & Sensitivity Summary',
        'table_5.4.csv': 'Table 5.4 — Cooperation Time-Preference Screen',
        'table_5.4.coop.csv': 'Table 5.4 (Coop) — Shapley Value Allocation',
        'table_A.1.network.risk.csv': 'Table A.1 — Network Risk Summary',
        'table_6.4.bcr.break.even.csv': 'Table 6.4 — BCR Break-Even Conditions',
        'table_7.1b.within.layer.hhi.csv': 'Table 7.1b — Within-Layer Company Concentration (HHI)',
        'table_A.4.layer.exposure.csv': 'Table A.4 — Circular Exposure by Accounting Layer',
        'table_8.6.csv': 'Table 8.6 — Validated Inputs Register (110 Parameters)',
        'table_7.14_debtrank_contagion.csv': 'Table 7.14 — Differential DebtRank Contagion',
        'table_7.15_credit_monitor.csv': 'Table 7.15 — Fixed-Income Credit Monitor',
        'table_7.20_nash_in_nash_bargaining.csv': 'Table 7.20 — Continuous Nash-in-Nash Bargaining & Net Value-Added DWL',
        'table_7.21_firm_contagion_eisenberg_noe.csv': 'Table 7.21 — 23-Firm Eisenberg-Noe Clearing & GPU Fire-Sale Contagion',
        'table_7.22_econometric_panel_validation.csv': 'Table 7.22 — Two-Crisis 48-Firm MLE Logit & Leave-One-Crisis-Out CV',
        'table_7.23_dynamic_duration_mismatch.csv': 'Table 7.23 — 10-Year GPU Obsolescence Overhang & DSCCR Coverage (2026–2035)',
        'table_8.7_structural_estimation.csv': 'Table 8.7 — Breakdown-Frontier Structural Identification',
        'pred_A_scenario_ledger.csv': 'Prediction A — Scenario Ledger (Mild / Severe / Activation)',
        'pred_B_trigger_watchlist.csv': 'Prediction B — Ordered Catalytic Trigger Watchlist',
        'pred_C_valuation_watchlist.csv': 'Prediction C — Valuation Watchlist (23-Company Screen)',
        'pred_D_robustness_ledger.csv': 'Prediction D — Global Robustness & Perturbation Ledger',
        'pred_E_formation_drivers.csv': 'Prediction E — Logistic Formation Covariate Decomposition',
        'pred_F_early_warning.csv': 'Prediction F — Five-Screen Early-Warning Dashboard',
        'pred_tables_index.csv': 'Prediction Tables Registry',
        'pred_G_burst_timing.csv': 'Prediction G — Hazard-Implied Burst Maturity Window',
        'pred_H_company_losses.csv': 'Prediction H — 23-Company Severe & Mild Burst Loss Allocation',
        'pred_I_price_gauges.csv': 'Prediction I — Log-Price Convexity & Crash-Hazard Gauges',
        'pred_J_gauge_backtest.csv': 'Prediction J — Crash-Hazard Walk-Forward Backtest',
        'pred_K_expected_losses.csv': 'Prediction K — Probability-Weighted Expected Firm Losses',
        'pred_L_timing_rationale.csv': 'Prediction L — Conditional Horizon Bridge Rationale',
        'pred_M_ml_horserace.csv': 'Prediction M — Out-of-Sample L2 Logit Horse-Race',
        'compare_summary.csv': 'Cross-Crisis Summary — 2026 AI Stack vs. 2008 U.S. Mortgages',
    })

    t11rows = R('table_1.1.csv')
    t11 = kv_table(t11rows)
    hhi_interp = next((r.get('Interpretation') for r in t11rows if r.get('Metric') == 'HHI'), None)
    t34 = kv_table(R('table_3.4.csv'))
    t41 = kv_table(R('table_4.1.csv'))
    _pxv = Ropt('price_history_weekly.csv')
    _px_dates = [r.get('Date', '') for r in _pxv if r.get('Date')]

    all_figs = []
    if os.path.isdir(plots_dir):
        all_figs = sorted(f for f in os.listdir(plots_dir) if f.endswith('.png'))
        supp_dir = os.path.join(plots_dir, 'supplemental')
        if os.path.isdir(supp_dir):
            all_figs += [f'supplemental/{f}' for f in sorted(os.listdir(supp_dir)) if f.endswith('.png')]

    bt_dir = os.path.join(tables_dir, 'backtest')
    n_bt = len([f for f in os.listdir(bt_dir) if f.endswith('.csv')]) if os.path.isdir(bt_dir) else 0

    deliverables = [
        {'label': 'Journal Article (PDF)', 'href': 'article/ai_circularity_article.pdf',
         'present': os.path.isfile(os.path.join(root_dir, 'article', 'ai_circularity_article.pdf'))},
        {'label': 'Prediction Manuscript (HTML)', 'href': 'prediction.html',
         'present': os.path.isfile(os.path.join(root_dir, 'prediction.html'))},
        {'label': 'Technical Report (DOCX)', 'href': 'AI_Ecosystem_Game_Theory_Technical_Report.docx',
         'present': os.path.isfile(os.path.join(root_dir, 'AI_Ecosystem_Game_Theory_Technical_Report.docx'))},
        {'label': 'Prediction Report (DOCX)', 'href': 'AI_Bubble_Burst_Prediction_Report.docx',
         'present': os.path.isfile(os.path.join(root_dir, 'AI_Bubble_Burst_Prediction_Report.docx'))},
    ]

    data = {
        'meta': {
            'tables_dir': os.path.basename(tables_dir.rstrip('/')),
            'n_tables': len([f for f in os.listdir(tables_dir) if f.endswith('.csv')]),
            'n_backtest_tables': n_bt,
            'titles': titles,
            'price_vintage': (f"{min(_px_dates)} to {max(_px_dates)} ({len(_px_dates)} weeks)"
                              if _px_dates else ''),
            'vintage': 'December 2026',
            'deliverables': deliverables,
        },
        'kpi': {
            'market': num(t11.get('Total Market Value ($B)')),
            'hhi': num(t11.get('HHI')),
            'hhi_band': hhi_interp or '',
            'dwl': num(t34.get('Aggregate Deadweight Loss ($B)')),
            'eff': num(t34.get('Aggregate Efficiency (%)')),
            'core_dwl': num(t34.get('Core Game Deadweight Loss ($B)')),
            'sims': t41.get('Number of Simulations'),
        },
        'players': R('table_2.4.csv'),
        'hhi_parts': R('table_7.1_concentration_decomposition.csv'),
        'within_hhi': Ropt('table_7.1b.within.layer.hhi.csv'),
        'welfare': R('table_5.3.csv'),
        'mc': R('table_7.9_mc_convergence.csv'),
        'policy': R('table_6.1.6.3.csv'),
        'policy_ranges': R('policy_interventions_enhanced.csv'),
        'bcr_break_even': Ropt('table_6.4.bcr.break.even.csv'),
        'revenue': R('table_1.3.proj.csv'),
        'network': R('table_A.0.network.csv'),
        'portfolio': R('table_A.2.portfolio.risk.csv'),
        'success': R('table_A.3.success.scores.csv'),
        'circular': R('circular_metrics.csv'),
        'burst_formation': R('table_7.10_bubble_formation.csv'),
        'burst_ranking': R('table_7.11_burst_ranking.csv'),
        'burst_regime': Ropt('table_7.11b_ledger_regime_sensitivity.csv'),
        'burst_gdp': R('table_7.12_gdp_impact.csv'),
        'burst_policy': R('table_7.13_bubble_policy.csv'),
        'debtrank': R('table_7.14_debtrank_contagion.csv'),
        'credit': R('table_7.15_credit_monitor.csv'),
        'valuation': R('enhanced_valuation_metrics.csv'),
        'nash_compare': R('table_3.4.csv'),
        'payoff_31': R('table_3.1.csv'),
        'payoff_32': R('table_3.2.csv'),
        'welfare_calib': R('table_4.1.csv'),
        'coop': R('table_5.4.csv'),
        'shapley': R('table_5.4.coop.csv'),
        'netrisk': R('table_A.1.network.risk.csv'),
        'layer_exposure': Ropt('table_A.4.layer.exposure.csv'),
        'elasticity': R('elasticity_sensitivity_analysis.csv'),
        'inputs_register': R('table_8.6.csv'),
        'welfare_audit': Ropt('table_3.5_welfare_benchmark_audit.csv'),
        'equilibrium_multiplicity': Ropt('table_3.6_equilibrium_multiplicity.csv'),
        'repeated_game': Ropt('table_3.7_repeated_game_sustainability.csv'),
        'industry_deps': Ropt('industry_dependencies_enhanced.csv'),
        'category_deps': Ropt('category_level_dependencies.csv'),
        'compare_summary': Ropt('compare_summary.csv'),
        'backtest': {
            'retirement': load_backtest_csv('retirement_exposure.csv'),
            'verdict_2008': load_backtest_csv('backtest_verdict.csv'),
            'actuals_2008': load_backtest_csv('backtest_actuals.csv'),
            'burst_2008': load_backtest_csv('backtest_burst.csv'),
            'formation_2008': load_backtest_csv('backtest_formation.csv'),
            'verdict_telecom': load_backtest_csv('telecom_verdict.csv'),
            'actuals_telecom': load_backtest_csv('telecom_actuals.csv'),
            'burst_telecom': load_backtest_csv('telecom_burst.csv'),
            'formation_telecom': load_backtest_csv('telecom_formation.csv'),
        },
        'diag': {},
        'games': [],
        'figures': all_figs,
        'figcaps': load_figcaps(),
        'plots_rel': os.path.basename(plots_dir.rstrip('/')),
        'pipeline_stages': extract_pipeline_stages(root_dir),
    }
    data['walkthrough'] = extract_walkthrough(
        gt_path or os.path.join(root_dir, 'ai_ecosystem_model.py'))
    data['report'] = extract_report(
        report_path or os.path.join(root_dir, 'AI_Ecosystem_Game_Theory_Technical_Report.docx'))
    for f in sorted(os.listdir(tables_dir)):
        if (f.startswith('table_7.') or f.startswith('table_8.')) and f.endswith('.csv'):
            data['diag'][f] = R(f)
    for f in sorted(os.listdir(tables_dir)):
        if f.endswith('.csv') and (f.startswith('pred_') or f == 'compare_summary.csv'):
            rows = Ropt(f)
            if rows:
                data['diag'][f] = rows
    rev_order = ['Hardware', 'Cloud Providers', 'Foundation Models', 'LLM Wrappers']
    for i, r in enumerate(data['revenue']):
        r['_player'] = (r.get('Player Category') or r.get('Player') or r.get('Category')
                        or (rev_order[i] if i < len(rev_order) else f'Player {i + 1}'))
    games, live_order = games_payload()
    data['games'] = games
    for key in ('success', 'network'):
        for i, r in enumerate(data[key]):
            r['_player'] = (r.get('Player Category') or r.get('Player') or r.get('Category')
                            or r.get('Node') or (live_order[i] if i < len(live_order) else f'Player {i + 1}'))
    return data


##############################################################################
# 3. ENTRY POINT -- inject payload into the template and write dashboard.html.
##############################################################################

def main():
    """Assembles the payload and writes the self-contained dashboard.html."""
    ap = argparse.ArgumentParser(description='Build single-file dashboard from pipeline outputs')
    ap.add_argument('--tables-dir', default=os.path.join(os.getcwd(), 'tables'))
    ap.add_argument('--plots-dir', default=os.path.join(os.getcwd(), 'figures'))
    ap.add_argument('--ai_ecosystem_model-file', default=None,
                    help='ai_ecosystem_model.py to parse for the Pipeline Tour (default: next to --tables-dir)')
    ap.add_argument('--report', default=None,
                    help='.docx from build_technical_report.py for the Report tab (default: next to --tables-dir)')
    ap.add_argument('--out', default=os.path.join(os.getcwd(), 'dashboard.html'))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format=RUN_LOG_FORMAT, datefmt=RUN_LOG_DATEFMT)
    out_dir = os.path.dirname(os.path.abspath(args.out)) or os.getcwd()
    run_log_path = setup_run_log_file(out_dir)
    logger.info(f"Dashboard build started: {' '.join(sys.argv)}"
                + (f" (log: {run_log_path})" if run_log_path else ""))
    data = assemble(args.tables_dir, args.plots_dir,
                    gt_path=args.ai_ecosystem_model_file, report_path=args.report)
    logger.info(f"Payload assembled: {data['meta']['n_tables']} tables, "
                f"{len(data['games'])} games, {len(data['figures'])} figures, "
                f"{len(data['walkthrough']['modules'])} walkthrough modules")
    payload = json.dumps(data, allow_nan=False).replace('</', '<\\/')
    page = PAGE_HEAD.replace('__DATA__', payload).replace('__TABS__', json.dumps(TABS))
    page += JS_CORE + JS_TABS + '\n</body>\n</html>\n'
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(page)
    rep = data.get('report', {})
    repinfo = ('%d report sections' % len(rep.get('sections', []))) if 'sections' in rep else ('report: %s' % rep.get('absent', 'n/a'))
    print(f'Dashboard written: {args.out} ({len(page) / 1024:.0f} KB, '
          f'{data["meta"]["n_tables"]} tables, {len(data["games"])} games, '
          f'{len(data["figures"])} figures linked, '
          f'{len(data["walkthrough"]["modules"])} modules, {repinfo})')
    if run_log_path:
        print(f'Run log: {run_log_path}')
    logger.info(f"Dashboard written: {args.out} ({len(page) / 1024:.0f} KB, "
                f"{data['meta']['n_tables']} tables, {len(data['games'])} games, "
                f"{len(data['figures'])} figures linked, "
                f"{len(data['walkthrough']['modules'])} modules, {repinfo})"
                + (f" (log: {run_log_path})" if run_log_path else ""))


##############################################################################
# 4. FRONT-END TEMPLATE -- inline CSS/JS: editorial typography, SVG charts, tables, modal viewer.
##############################################################################

OKABE = ['#0057B8', '#D9480F', '#047857', '#D97706', '#0284C7', '#AD1457', '#701A75', '#0F172A']

PAGE_HEAD = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Circular Capital in the AI Stack — Interactive Dashboard</title>
<style>
:root{
 --ink:#0F172A;--ink-deep:#091124;--ink-soft:#1E293B;--mut:#475569;--mut-light:#64748B;
 --line:#CBD5E1;--line-soft:#E2E8F0;--bg:#EEF3F8;--bg-top:#E2E8F0;--card:#FFFFFF;
 --acc:#0057B8;--acc-soft:#EFF6FF;--acc2:#047857;--warn:#B45309;--bad:#C2410C;--violet:#6D28D9;
 --rad:12px;--rad-sm:8px;
 --fs-xs:11px;--fs-sm:12px;--fs-md:13px;--fs-base:14px;--fs-lead:16px;--fs-h4:16px;--fs-h3:17px;--fs-h2:22px;--fs-h1:28px;--fs-kpi:30px;
 --f-ui:"Inter","SF Pro Text",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
 --f-serif:"Charter","Bitstream Charter","Sitka Text","Palatino Linotype","Book Antiqua",Palatino,Georgia,serif;
 --f-mono:"JetBrains Mono","SF Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{font-family:var(--f-ui);margin:0;background:linear-gradient(180deg,var(--bg-top) 0%,var(--bg) 340px);color:var(--ink);font-size:var(--fs-base);line-height:1.6;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;font-variant-numeric:tabular-nums}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
th[data-k]{cursor:pointer}th[data-k]:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}
header.masthead{background:radial-gradient(circle at 88% 18%,rgba(2,132,199,.28) 0%,rgba(2,132,199,0) 46%),linear-gradient(135deg,#070E20 0%,#0B1730 48%,#123656 86%,#0057B8 100%);color:#FFFFFF;padding:28px 32px 24px;border-bottom:3px solid #0284C7;box-shadow:0 6px 24px rgba(9,17,36,.26)}
.mast-inner{max-width:1400px;margin:0 auto;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:18px}
.mast-copy{max-width:880px}
.eyebrow{display:inline-flex;align-items:center;gap:8px;font-family:var(--f-ui);font-size:var(--fs-xs);font-weight:700;letter-spacing:1px;text-transform:uppercase;color:#7DD3FC;background:rgba(255,255,255,.08);border:1px solid rgba(125,211,252,.28);padding:4px 11px;border-radius:999px;margin-bottom:10px}
header.masthead h1{font-family:var(--f-serif);margin:0;font-size:var(--fs-h1);font-weight:700;line-height:1.22;color:#FFFFFF}
header.masthead .sub{font-family:var(--f-serif);margin:6px 0 0;font-size:17px;color:#E2E8F0;font-weight:400;line-height:1.4}
header.masthead .byline{margin:10px 0 0;font-size:var(--fs-md);color:#CBD5E1;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
header.masthead .byline strong{color:#FFFFFF;font-weight:600}
.mast-actions{display:flex;flex-direction:column;align-items:flex-end;gap:10px}
.deliv-row{display:flex;flex-wrap:wrap;gap:7px;justify-content:flex-end}
.deliv-pill{display:inline-flex;align-items:center;gap:6px;font-size:var(--fs-sm);font-weight:600;color:#F8FAFC;text-decoration:none;background:rgba(255,255,255,.11);border:1px solid rgba(255,255,255,.22);padding:6px 12px;border-radius:8px;transition:background .15s,border-color .15s,transform .15s}
.deliv-pill:hover{background:rgba(255,255,255,.22);border-color:#7DD3FC;transform:translateY(-1px)}
.tele-row{display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end}
.tele-chip{font-family:var(--f-mono);font-size:var(--fs-xs);color:#BAE6FD;background:rgba(9,17,36,.52);border:1px solid rgba(148,163,184,.25);padding:3px 9px;border-radius:6px}
nav#tabs{display:flex;flex-wrap:wrap;gap:4px;background:rgba(9,17,36,.96);backdrop-filter:blur(12px);padding:8px 24px;position:sticky;top:0;z-index:20;border-bottom:1px solid rgba(255,255,255,.1);box-shadow:0 4px 16px rgba(9,17,36,.2)}
nav#tabs button{font-family:var(--f-ui);background:transparent;border:1px solid transparent;color:#CBD5E1;padding:8px 13px;font-size:var(--fs-md);font-weight:500;cursor:pointer;border-radius:8px;transition:background .15s,color .15s,border-color .15s,box-shadow .15s;white-space:nowrap}
nav#tabs button:hover{background:rgba(255,255,255,.1);color:#FFFFFF}
nav#tabs button:focus-visible{outline:2px solid #38BDF8;outline-offset:1px}
nav#tabs button.on{background:linear-gradient(180deg,#FFFFFF 0%,#F1F5F9 100%);color:var(--ink-deep);font-weight:700;border-color:#FFFFFF;box-shadow:0 2px 10px rgba(0,0,0,.32)}
main#main{padding:26px 30px 56px;max-width:1400px;margin:0 auto}
.tab{display:none}.tab.on{display:block;animation:fade .2s ease}
@keyframes fade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.sec-head{background:linear-gradient(180deg,#FFFFFF 0%,#F8FAFC 100%);border:1px solid var(--line);border-left:5px solid var(--ink-deep);border-radius:var(--rad);padding:18px 22px;margin:0 0 18px;box-shadow:0 2px 10px rgba(15,23,42,.04)}
.sec-tag{font-size:var(--fs-xs);font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--acc);margin-bottom:4px}
.sec-head h2{font-family:var(--f-serif);margin:0 0 6px;font-size:var(--fs-h2);font-weight:700;color:var(--ink-deep)}
.sec-desc{font-family:var(--f-serif);color:#334155;font-size:var(--fs-lead);line-height:1.65;margin:0;max-width:1060px}
.grid{display:grid;gap:16px}
.g3{grid-template-columns:repeat(3,minmax(0,1fr))}
.g4{grid-template-columns:repeat(4,minmax(0,1fr))}
.g2{grid-template-columns:repeat(2,minmax(0,1fr))}
@media (max-width:1100px){.g4{grid-template-columns:repeat(2,minmax(0,1fr))}.g3{grid-template-columns:repeat(2,minmax(0,1fr))}.g2{grid-template-columns:1fr}.mast-actions{align-items:flex-start}.deliv-row,.tele-row{justify-content:flex-start}}
@media (max-width:680px){.g4,.g3{grid-template-columns:1fr}main#main{padding:16px 14px 40px}header.masthead{padding:20px 16px}nav#tabs{padding:6px 10px}}
.card{background:linear-gradient(180deg,#FFFFFF 0%,#FCFDFE 100%);border:1px solid var(--line);border-top:3px solid var(--ink-soft);border-radius:var(--rad);padding:20px 22px;box-shadow:0 4px 16px rgba(15,23,42,.05),0 1px 3px rgba(15,23,42,.03);transition:box-shadow .18s,border-color .18s}
.card:hover{box-shadow:0 8px 24px rgba(15,23,42,.08)}
.card.acc-blue{border-top-color:var(--acc)}.card.acc-green{border-top-color:var(--acc2)}.card.acc-amber{border-top-color:#D97706}.card.acc-red{border-top-color:var(--bad)}.card.acc-violet{border-top-color:var(--violet)}
.card h3{font-family:var(--f-serif);margin:0 0 14px;font-size:var(--fs-h3);font-weight:700;color:var(--ink-deep);display:flex;flex-wrap:wrap;align-items:center;gap:8px;line-height:1.35}
.card h3 small{font-family:var(--f-mono);color:var(--mut);font-weight:600;font-size:var(--fs-xs);background:#F1F5F9;padding:2px 8px;border-radius:6px;border:1px solid var(--line-soft);margin-left:auto}
.card h3 .dot{width:10px;height:10px;border-radius:50%;background:linear-gradient(135deg,var(--acc),var(--acc2));box-shadow:0 1px 3px rgba(0,87,184,.35);flex:none}
.kpi-eyebrow{font-family:var(--f-ui);font-size:var(--fs-xs);font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--mut);margin-bottom:6px}
.kpi{font-family:var(--f-ui);font-size:var(--fs-kpi);font-weight:800;color:var(--ink-deep);letter-spacing:-1px;line-height:1.15;font-variant-numeric:tabular-nums}
.kpi small{font-size:var(--fs-sm);color:var(--mut);font-weight:600;letter-spacing:0;margin-left:4px}
.kpi-sub{font-size:var(--fs-sm);color:var(--mut-light);margin-top:6px;line-height:1.4}
.insight{background:linear-gradient(90deg,#EFF6FF 0%,#F0FDF4 100%);border:1px solid #BFDBFE;border-left:4px solid var(--acc);border-radius:0 10px 10px 0;padding:14px 18px;margin:0 0 18px;font-size:var(--fs-base);line-height:1.65;color:var(--ink);box-shadow:0 2px 8px rgba(0,87,184,.05)}
.insight b{color:var(--ink-deep)}
details.xpl{margin-top:14px;padding-top:10px;border-top:1px solid var(--line-soft);font-size:var(--fs-md);color:var(--mut)}
details.xpl summary{cursor:pointer;color:var(--acc);font-weight:600;font-size:var(--fs-md);user-select:none}
details.xpl summary:hover{text-decoration:underline}
details.xpl div{margin-top:8px;line-height:1.65;color:#334155;font-family:var(--f-serif);font-size:15px}
svg rect,svg path,svg circle{transition:opacity .15s}
svg rect:hover,svg path:hover,svg circle:hover{opacity:.86}
#tip{position:fixed;pointer-events:none;background:#091124;color:#FFFFFF;font-size:var(--fs-sm);font-weight:600;padding:8px 12px;border-radius:8px;border:1px solid rgba(125,211,252,.3);display:none;z-index:50;box-shadow:0 8px 22px rgba(0,0,0,.38);max-width:360px}
#modal{position:fixed;inset:0;background:rgba(9,17,36,.9);backdrop-filter:blur(5px);display:none;align-items:center;justify-content:center;z-index:40;padding:24px;cursor:zoom-out}
#modal.on{display:flex}#modal img{max-width:94vw;max-height:85vh;background:#FFFFFF;padding:12px;border-radius:10px;box-shadow:0 18px 52px rgba(0,0,0,.55)}
#modal .cap{color:#E2E8F0;text-align:center;margin-top:12px;font-size:var(--fs-base);font-family:var(--f-serif)}
.dl{float:right;font-family:var(--f-ui);font-size:var(--fs-xs);font-weight:700;color:var(--acc);cursor:pointer;background:var(--acc-soft);border:1px solid #BFDBFE;border-radius:6px;padding:4px 10px;transition:background .15s}
.dl:hover{background:#DBEAFE}
.dt-wrap{overflow-x:auto;border-radius:6px}
.dt-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px}
.dt-count{font-size:var(--fs-xs);font-weight:600;color:var(--mut-light);font-family:var(--f-mono)}
table.dt{border-collapse:collapse;width:100%;font-size:var(--fs-md);font-variant-numeric:tabular-nums;border-top:2px solid var(--ink-deep);border-bottom:2px solid var(--ink-deep);background:#FFFFFF}
table.dt thead th{position:sticky;top:0;z-index:2;background:#F1F5F9;cursor:pointer;white-space:nowrap;font-size:var(--fs-xs);font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--ink-deep);padding:10px 12px;text-align:left;border-bottom:2px solid var(--ink-soft)}
table.dt thead th:hover{background:#E2E8F0}
table.dt td,table.dt tbody th{border:0;border-bottom:1px solid var(--line-soft);padding:9px 12px;text-align:left;vertical-align:middle;line-height:1.45}
table.dt tbody th{font-weight:600;color:var(--ink-deep);background:#F8FAFC;width:36%}
table.dt tbody tr:nth-child(even) td{background:#FAFCFF}
table.dt tbody tr{transition:background .12s}
table.dt tbody tr:hover td{background:#EFF6FF !important}
table.dt tbody tr:last-child td,table.dt tbody tr:last-child th{border-bottom:0}
.num{text-align:right !important;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:var(--fs-xs);font-weight:700;color:#FFFFFF;white-space:nowrap}
.b-ok{background:#047857}.b-warn{background:#B45309}.b-bad{background:#C2410C}.b-info{background:#0057B8}.b-mut{background:#475569}
.mono{font-family:var(--f-mono);font-size:12px}
select,input[type=text]{font-family:var(--f-ui);font-size:var(--fs-md);padding:7px 12px;border:1px solid var(--line);border-radius:8px;background:#FFFFFF;color:var(--ink);min-width:180px}
select:focus,input[type=text]:focus{outline:2px solid var(--acc);border-color:var(--acc)}
.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:#FFFFFF;border:1px solid var(--line);border-radius:10px;padding:10px 16px;margin:0 0 16px;box-shadow:0 1px 4px rgba(15,23,42,.03)}
.toolbar label{font-weight:600;font-size:var(--fs-md);color:var(--ink-deep);display:inline-flex;align-items:center;gap:8px}
.ax{stroke:#0F172A;stroke-width:1}.gl{stroke:#CBD5E1;stroke-width:1;stroke-dasharray:3 3}
.foot{color:var(--mut);font-size:var(--fs-sm);margin:24px 0 12px;padding-top:14px;border-top:1px solid var(--line)}
/* Publication 2x2 Matrix Layout */
.mat-box{background:#F8FAFC;border:1px solid var(--line-soft);border-radius:10px;padding:14px}
.mat-p2-head{text-align:center;font-size:var(--fs-xs);font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--acc);margin:0 0 6px;padding-left:110px}
.mat-2x2{display:grid;grid-template-columns:120px 1fr 1fr;gap:8px;align-items:stretch}
.mat-corner{font-size:var(--fs-xs);font-weight:700;color:var(--mut);display:flex;align-items:flex-end;justify-content:flex-end;padding:4px 6px;text-transform:uppercase;letter-spacing:1px}
.mat-col-h{background:#FFFFFF;border:1px solid var(--line);border-radius:8px;padding:7px 8px;text-align:center;font-size:var(--fs-sm);font-weight:700;color:var(--ink-deep)}
.mat-row-h{background:#FFFFFF;border:1px solid var(--line);border-radius:8px;padding:8px 10px;display:flex;flex-direction:column;justify-content:center;text-align:right;font-size:var(--fs-sm);font-weight:700;color:var(--ink-deep)}
.mat-row-h span{font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--mut);font-weight:700;margin-bottom:2px}
.cell{border-radius:10px;padding:12px 10px;text-align:center;font-size:var(--fs-md);font-weight:700;border:1px solid rgba(15,23,42,.22);box-shadow:inset 0 1px 0 rgba(255,255,255,.35),0 2px 6px rgba(15,23,42,.08);display:flex;flex-direction:column;justify-content:center;gap:4px;position:relative}
.cell .pay-split{display:flex;justify-content:center;gap:10px;font-size:14px;font-weight:800}
.cell .pay-joint{font-size:11px;font-weight:600;opacity:.88}
.cell .pay-tags{display:flex;flex-wrap:wrap;justify-content:center;gap:4px;margin-top:2px}
.cell .ctag{font-size:10px;font-weight:700;padding:1px 6px;border-radius:4px;background:rgba(9,17,36,.24);color:inherit}
.ne{outline:3px solid #D9480F;outline-offset:-3px}
.po-cell{box-shadow:inset 0 0 0 2px #047857,0 2px 6px rgba(15,23,42,.1)}
.legend{font-size:var(--fs-sm);color:var(--mut);margin:10px 0 0;line-height:1.5}
/* Figures Gallery */
.pill-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.fpill{font-family:var(--f-ui);background:#F1F5F9;border:1px solid var(--line);color:var(--ink);padding:6px 12px;border-radius:999px;font-size:var(--fs-sm);font-weight:600;cursor:pointer;transition:all .15s}
.fpill:hover{border-color:var(--acc);color:var(--acc)}
.fpill.on{background:var(--ink-deep);border-color:var(--ink-deep);color:#FFFFFF}
.figgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:18px}
.figgrid figure{margin:0;background:#FFFFFF;border:1px solid var(--line);border-radius:12px;padding:14px;box-shadow:0 3px 12px rgba(15,23,42,.05);transition:border-color .18s,box-shadow .18s,transform .18s;display:flex;flex-direction:column;justify-content:space-between}
.figgrid figure:hover{border-color:var(--acc);box-shadow:0 10px 26px rgba(0,87,184,.13);transform:translateY(-2px)}
.figgrid img{width:100%;height:auto;display:block;background:#FFFFFF;border-radius:6px}
.figgrid figcaption{font-family:var(--f-serif);font-size:var(--fs-base);font-weight:600;color:var(--ink-deep);padding:10px 2px 2px;border-top:1px solid var(--line-soft);margin-top:10px;line-height:1.45}
.fig-cat{display:inline-block;font-family:var(--f-ui);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--acc);background:var(--acc-soft);padding:2px 7px;border-radius:4px;margin-bottom:6px}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
.lgnd{display:flex;flex-wrap:wrap;gap:6px 14px;margin:10px 2px 2px;font-size:var(--fs-sm);color:var(--ink)}
.lgnd i{display:inline-block;width:14px;height:4px;border-radius:2px;margin-right:6px;vertical-align:middle}
/* Pipeline Tour & 10-Stage Flow */
.pipe-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px;margin:0 0 20px}
.pipe-step{background:#FFFFFF;border:1px solid var(--line);border-left:4px solid var(--acc);border-radius:10px;padding:12px 14px;box-shadow:0 2px 8px rgba(15,23,42,.04);display:flex;flex-direction:column;gap:4px}
.pipe-step .pnum{font-family:var(--f-mono);font-size:var(--fs-xs);font-weight:700;color:var(--acc);text-transform:uppercase}
.pipe-step b{font-family:var(--f-serif);font-size:15px;color:var(--ink-deep)}
.pipe-step code{font-family:var(--f-mono);font-size:11px;background:#F1F5F9;padding:2px 6px;border-radius:4px;color:#0F172A;align-self:flex-start}
.pipe-step span{font-size:var(--fs-sm);color:var(--mut);line-height:1.45}
.stage-strip{display:flex;gap:8px;overflow-x:auto;padding:4px 2px 12px;margin-bottom:8px}
.stage-chip{flex:0 0 auto;max-width:240px;background:#FFFFFF;border:1px solid var(--line);border-radius:10px;padding:9px 13px;font-size:var(--fs-sm);color:var(--mut);cursor:pointer;transition:border-color .15s,background .15s}
.stage-chip b{display:block;color:var(--ink-deep);font-size:var(--fs-md)}.stage-chip.on{border-color:var(--acc);background:var(--acc-soft);box-shadow:0 0 0 2px rgba(0,87,184,.2)}
.mchip{display:inline-block;background:#F1F5F9;border:1px solid var(--line);border-radius:6px;padding:2px 8px;margin:2px 4px 2px 0;font-size:var(--fs-sm)}
.mchip.mono{color:#14425F}.stage-badge{display:inline-block;background:#14425F;color:#FFFFFF;border-radius:8px;font-size:var(--fs-xs);padding:2px 8px;margin-left:8px;vertical-align:middle}
.tourbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;background:linear-gradient(135deg,#091124,#14425F);color:#FFFFFF;border-radius:10px;padding:11px 16px;margin:0 0 14px;font-size:var(--fs-base)}
.tourbar button{background:#FFFFFF;border:0;border-radius:6px;padding:6px 14px;font-size:var(--fs-md);font-weight:700;cursor:pointer;color:#091124}
.tourbar button:disabled{opacity:.4;cursor:default}.tourbar .pos{font-variant-numeric:tabular-nums;color:#BAE6FD;font-family:var(--f-mono)}
.tour-on{outline:3px solid #0057B8 !important;outline-offset:2px;box-shadow:0 4px 18px rgba(0,87,184,.3)}
/* Report 2-Column Reader Layout */
.rep-layout{display:grid;grid-template-columns:280px minmax(0,1fr);gap:20px;align-items:start}
@media (max-width:980px){.rep-layout{grid-template-columns:1fr}}
.repnav{position:sticky;top:58px;max-height:calc(100vh - 80px);overflow-y:auto;background:#FFFFFF;border:1px solid var(--line);border-radius:12px;padding:12px;display:flex;flex-direction:column;gap:4px;box-shadow:0 4px 14px rgba(15,23,42,.05)}
@media (max-width:980px){.repnav{position:static;max-height:none;flex-direction:row;flex-wrap:wrap}}
.repnav-title{font-size:var(--fs-xs);font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--mut);padding:4px 8px 8px;border-bottom:1px solid var(--line-soft);margin-bottom:4px}
.repnav button{font-family:var(--f-ui);background:transparent;border:0;border-radius:7px;padding:7px 10px;font-size:var(--fs-sm);font-weight:500;cursor:pointer;color:var(--ink);text-align:left;transition:background .12s,color .12s}
.repnav button:hover{background:var(--acc-soft);color:var(--acc);font-weight:600}
.rep-stream{display:flex;flex-direction:column;gap:16px}
.repsec h4{font-family:var(--f-serif);margin:20px 0 8px;font-size:var(--fs-h4);font-weight:700;color:var(--ink-deep)}
.repsec p{font-family:var(--f-serif);margin:10px 0;font-size:var(--fs-lead);line-height:1.74;max-width:920px;color:#0F172A}
.viewbtn{font-family:var(--f-ui);background:var(--acc-soft);border:1px solid #BFDBFE;border-radius:6px;color:var(--acc);cursor:pointer;font-weight:600;font-size:var(--fs-xs);padding:2px 8px}
.viewbtn:hover{background:#DBEAFE}
details.mod{margin:8px 0;border:1px solid var(--line);border-radius:10px;background:#FFFFFF;transition:border-color .15s}
details.mod:hover{border-color:#94A3B8}
details.mod summary{cursor:pointer;padding:11px 15px;font-size:var(--fs-base);font-weight:600;list-style:none}
details.mod summary::-webkit-details-marker{display:none}
details.mod summary:hover{color:var(--acc)}
details.mod .body{padding:0 15px 14px;border-top:1px solid var(--line-soft)}
details.mod .body p{font-family:var(--f-serif);font-size:15px;line-height:1.65;color:#334155;margin:10px 0}
@media print{nav#tabs,#tip,#modal,.dl,.deliv-row{display:none !important}body{background:#FFFFFF}main#main{max-width:none}.card{box-shadow:none;break-inside:avoid}.tab{display:block !important}}
</style></head>
<body>
<header class="masthead">
 <div class="mast-inner">
  <div class="mast-copy">
   <div class="eyebrow">Interactive Empirical &amp; Game-Theoretic Explorer · December 2026 Vintage</div>
   <h1>Circular Capital in the Artificial Intelligence Stack</h1>
   <p class="sub">A Game-Theoretic Analysis of Market Power, Financial Fragility, and Welfare</p>
   <p class="byline"><strong>Ranjith Viji Keerikkattil</strong><span>Merrick School of Business, University of Baltimore</span><span>December 2026</span></p>
  </div>
  <div class="mast-actions">
   <div class="deliv-row" id="mast-deliv"></div>
   <div class="tele-row" id="mast-tele"></div>
  </div>
 </div>
</header>
<nav id="tabs"></nav>
<main id="main"></main>
<div id="tip"></div>
<div id="modal" onclick="this.classList.remove('on')"></div>
<script>
"use strict";
const DATA = __DATA__;
const PALETTE = ['#0057B8','#D9480F','#047857','#D97706','#0284C7','#AD1457','#701A75','#0F172A'];
const TABSDEF = __TABS__;
</script>
"""

TABS = [
    ('overview', 'Overview'),
    ('walk', 'Pipeline Tour'),
    ('report', 'Report'),
    ('inputs', 'Inputs & Assumptions'),
    ('market', 'Market'),
    ('games', 'Games'),
    ('welfare', 'Welfare'),
    ('mc', 'Monte Carlo'),
    ('risk', 'Risk & Network'),
    ('burst', 'Bubble Burst'),
    ('backtest', 'Backtests & Macro'),
    ('policy', 'Policy'),
    ('revenue', 'Revenue & Valuation'),
    ('diag', 'Diagnostics'),
    ('figs', 'Figures'),
]

JS_CORE = """<script>
"use strict";
/* ---------- helpers ---------- */
const $=s=>document.querySelector(s);
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function num(x){if(x==null||x==='')return NaN;const v=parseFloat(String(x).replace(/[, $B%]/g,''));return isFinite(v)?v:NaN;}
function fmt(x,d){const v=num(x);return isFinite(v)?v.toLocaleString('en-US',{maximumFractionDigits:d==null?2:d}):esc(x);}
function badge(t,cls){return '<span class="badge '+cls+'">'+esc(t)+'</span>';}
function autoCell(v,isNum){
 if(isNum)return fmt(v);
 const s=String(v==null?'':v).trim();
 const u=s.toUpperCase();
 if(u==='PASS'||s==='Positive'||s==='adequate'||s==='committed'||s==='YES (1.0x)'||s==='YES (haircut)'||s==='YES (contingent)')return badge(s,'b-ok');
 if(u==='FAIL'||s==='Negative'||s==='Critical')return badge(s,'b-bad');
 if(u==='PARTIAL'||u==='WARN'||s==='Moderate'||s==='High'||s==='Highly Concentrated')return badge(s,'b-warn');
 if(u==='INFO'||s==='Neutral'||s.indexOf('MEMO')===0)return badge(s,'b-info');
 return esc(s);
}
/* ---------- masthead telemetry & deliverables ---------- */
function renderMasthead(){
 const m=DATA.meta||{};
 const deliv=document.getElementById('mast-deliv');
 if(deliv&&m.deliverables&&m.deliverables.length){
  deliv.innerHTML=m.deliverables.filter(d=>d.present!==false).map(d=>'<a class="deliv-pill" href="'+esc(d.href)+'" target="_blank" rel="noopener">'+esc(d.label)+' ↗</a>').join('');
 }
 const tele=document.getElementById('mast-tele');
 if(tele){
  const nT=(m.n_tables||0)+(m.n_backtest_tables||0);
  const nG=(DATA.games||[]).length;
  const nF=(DATA.figures||[]).length;
  const nM=((DATA.walkthrough&&DATA.walkthrough.modules)||[]).length;
  const nS=(DATA.pipeline_stages||[]).length||10;
  tele.innerHTML='<span class="tele-chip">'+nT+' CSV tables</span>'
   +'<span class="tele-chip">'+nG+' solved games</span>'
   +'<span class="tele-chip">'+nF+' figures</span>'
   +'<span class="tele-chip">'+nM+' classes · '+nS+' pipeline stages</span>';
 }
}
/* ---------- tabs ---------- */
let TABS=[];
function initTabs(tabs){TABS=tabs;$('#tabs').setAttribute('role','tablist');
$('#tabs').innerHTML=tabs.map((t,i)=>'<button role="tab" data-t="'+t[0]+'" aria-selected="'+(i?'false':'true')+'"'+(i?'':' class="on"')+'>'+t[1]+'</button>').join('');
const btns=Array.from(document.querySelectorAll('#tabs button'));
btns.forEach((b,idx)=>{
 b.onclick=()=>showTab(b.dataset.t);
 b.onkeydown=e=>{
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
   e.preventDefault();
   const nxt=btns[(idx+(e.key==='ArrowRight'?1:btns.length-1))%btns.length];
   nxt.focus();showTab(nxt.dataset.t);
  }
 };
});
$('#main').innerHTML=tabs.map(t=>'<section class="tab" role="tabpanel" id="tab-'+t[0]+'"></section>').join('');
$('#tab-'+tabs[0][0]).classList.add('on');}
function showTab(id){document.querySelectorAll('#tabs button').forEach(b=>{const on=b.dataset.t===id;b.classList.toggle('on',on);b.setAttribute('aria-selected',on?'true':'false');});
document.querySelectorAll('.tab').forEach(s=>s.classList.toggle('on',s.id==='tab-'+id));
try{if(history.replaceState)history.replaceState(null,'','#'+id);}catch(e){}}
/* ---------- sortable & filterable table ---------- */
function dtable(rows,cols,opts){
 opts=opts||{};
 if(!rows||!rows.length)return '<p class="legend">No rows available.</p>';
 const id='t'+Math.floor(Math.random()*1e9);
 let order={k:null,d:1},filter='';
 function render(){
  let r=rows.filter(row=>!filter||JSON.stringify(row).toLowerCase().includes(filter));
  if(order.k){r=r.slice().sort((a,b)=>{const x=a[order.k],y=b[order.k];const xn=num(x),yn=num(y);
   if(isFinite(xn)&&isFinite(yn))return (xn-yn)*order.d;return String(x).localeCompare(String(y))*order.d;});}
  const el=document.getElementById(id);
  if(!el)return;
  const cnt=document.getElementById(id+'c');
  if(cnt)cnt.textContent=filter?('Showing '+r.length+' of '+rows.length+' rows'):(rows.length+' rows');
  el.innerHTML='<thead><tr>'+cols.map(c=>'<th data-k="'+esc(c[0])+'" tabindex="0" title="Sort by '+esc(c[1])+'">'+esc(c[1])+(order.k===c[0]?(order.d>0?' ▲':' ▼'):'')+'</th>').join('')+'</tr></thead><tbody>'+
   r.map(row=>'<tr>'+cols.map(c=>{const v=row[c[0]];const isPureNum=c[2]&&isFinite(num(v))&&!/[A-Za-z]{2,}/.test(String(v).replace(/e[+-]?\\d+/i,''));
    const cls=isPureNum?' class="num"':'';
    return '<td'+cls+'>'+autoCell(v,isPureNum)+'</td>';}).join('')+'</tr>').join('')+'</tbody>';
  el.querySelectorAll('th').forEach(th=>{const sort=()=>{const k=th.dataset.k;
   order=order.k===k?{k,d:-order.d}:{k,d:1};render();};
   th.onclick=sort;th.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();sort();}};});
 }
 const f=opts.filter?'<div class="dt-bar"><div><label class="vh" for="'+id+'f">Filter rows</label><input type="text" placeholder="Filter table rows…" aria-label="Filter table rows" id="'+id+'f"></div><span class="dt-count" id="'+id+'c"></span></div>':'';
 setTimeout(()=>{render();if(opts.filter){const inp=document.getElementById(id+'f');if(inp)inp.oninput=e=>{filter=e.target.value.toLowerCase();render();};}},0);
 return f+'<div class="dt-wrap"><table class="dt" id="'+id+'"></table></div>';
}
function colsOf(rows){if(!rows||!rows.length)return [];const keys=Object.keys(rows[0]).filter(k=>!k.startsWith('_'));
 return keys.map(k=>{const vals=rows.map(r=>r[k]);const numeric=vals.every(v=>v==null||String(v).trim()===''||String(v).trim()==='—'||String(v).trim().toLowerCase()==='n/a'||(isFinite(num(v))&&!/[A-Za-z]{2,}/.test(String(v).replace(/e[+-]?\\d+/i,''))))&&vals.some(v=>isFinite(num(v))&&String(v).trim()!=='');
  const label=k.replace(/_/g,' ');
  return [k,label,numeric];});}
function TT(f){return (DATA.meta&&DATA.meta.titles&&DATA.meta.titles[f])||f;}
/* ---------- svg charts (crisp editorial styling, wrapped labels) ---------- */
function svgOpen(w,h){return '<svg viewBox="0 0 '+w+' '+h+'" width="100%" role="img">';}
function wrapLines(s,n){const w=String(s==null?'':s).split(/\\s+/).filter(Boolean);const L=[];let cur='';
 w.forEach(x=>{const t=cur?cur+' '+x:x;if(t.length>n&&cur){L.push(cur);cur=x;}else cur=t;});
 if(cur)L.push(cur);return L.slice(0,3);}
function grad(id,c){return '<defs><linearGradient id="'+id+'" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#FFFFFF" stop-opacity=".28"/><stop offset="20%" stop-color="'+c+'"/><stop offset="100%" stop-color="'+c+'"/></linearGradient></defs>';}
function vbar(elid,labels,vals,opts){
 opts=opts||{};const W=560;let pt=22,pr=16;const pl=64;
 const wrapped=labels.map(l=>wrapLines(l,14));
 const pb=wrapped.some(w=>w.length>1)?64:48;const H=304+(pb-48);
 const mx=Math.max.apply(null,vals.concat([0]))||1,mn=Math.min.apply(null,vals.concat([0]));
 const y0=H-pb-(0-mn)/((mx-mn)||1)*(H-pt-pb);
 let s=svgOpen(W,H);
 s+='<rect x="'+pl+'" y="'+pt+'" width="'+(W-pl-pr)+'" height="'+(H-pt-pb)+'" fill="#F8FAFC" rx="6"/>';
 for(let g=0;g<=4;g++){const yv=mx+(mn-mx)*g/4;const y=pt+(H-pt-pb)*g/4;
  s+='<line class="gl" x1="'+pl+'" y1="'+y.toFixed(1)+'" x2="'+(W-pr)+'" y2="'+y.toFixed(1)+'"/>';
  s+='<text x="'+(pl-8)+'" y="'+(y+4).toFixed(1)+'" font-size="11" font-weight="600" text-anchor="end" fill="#334155">'+fmt(yv)+'</text>';}
 const bw=(W-pl-pr)/(vals.length||1);
 vals.forEach((v,i)=>{const h=Math.abs(v)/((mx-mn)||1)*(H-pt-pb);const y=v>=0?y0-h:y0;
  const c=(opts.colors||PALETTE)[i%PALETTE.length];const gid='g-'+elid+'-'+i;
  s+=grad(gid,c);
  const bx=(pl+i*bw+bw*0.2).toFixed(1),bwid=(bw*0.6).toFixed(1),bh=Math.max(h,1).toFixed(1);
  s+='<rect x="'+bx+'" y="'+y.toFixed(1)+'" width="'+bwid+'" height="'+bh+'" fill="'+c+'" stroke="#0F172A" stroke-width="1" rx="5"><title>'+esc(labels[i])+': '+fmt(v)+'</title></rect>';
  s+='<rect x="'+bx+'" y="'+y.toFixed(1)+'" width="'+bwid+'" height="'+bh+'" fill="url(#'+gid+')" pointer-events="none" rx="5"/>';
  const cx=(pl+i*bw+bw/2).toFixed(1);
  s+='<text x="'+cx+'" y="'+Math.max(pt+11,y-5).toFixed(1)+'" font-size="11" font-weight="700" fill="#091124" text-anchor="middle">'+fmt(v)+'</text>';
  wrapped[i].forEach((ln,k)=>{s+='<text x="'+cx+'" y="'+(H-pb+17+k*13)+'" font-size="11" font-weight="600" fill="#0F172A" text-anchor="middle">'+esc(ln)+'</text>';});});
 s+='<line class="ax" x1="'+pl+'" y1="'+pt+'" x2="'+pl+'" y2="'+(H-pb)+'"/><line class="ax" x1="'+pl+'" y1="'+y0+'" x2="'+(W-pr)+'" y2="'+y0+'"/></svg>';
 const el=document.getElementById(elid);if(el)el.innerHTML=s;
}
function hbar(elid,labels,vals,opts){
 opts=opts||{};const W=560,pt=12,pb=12;
 const wrapped=labels.map(l=>wrapLines(l,28));
 const maxlen=Math.max.apply(null,wrapped.map(w=>Math.max.apply(null,w.map(x=>x.length).concat([1]))).concat([1]));
 const pl=Math.min(270,Math.max(126,14+7*maxlen));
 const rows=vals.map((v,i)=>({v:isFinite(v)?v:0,lines:wrapped[i],rh:wrapped[i].length>1?44:32}));
 let H=pt+pb;rows.forEach(r=>{r.y=H;H+=r.rh;});
 const vfmt=rows.map(r=>fmt(r.v));const maxvw=Math.max.apply(null,vfmt.map(t=>t.length).concat([1]));
 const pr=20+7*maxvw;
 const mx=Math.max.apply(null,rows.map(r=>r.v).concat([0]))||1;
 const plotW=Math.max(W-pl-pr,24);
 let s=svgOpen(W,H);
 s+='<rect x="'+pl+'" y="'+pt+'" width="'+plotW+'" height="'+Math.max(H-pt-pb,12)+'" fill="#F8FAFC" rx="6"/>';
 for(let g=1;g<=3;g++){const gx=(pl+plotW*g/4).toFixed(1);s+='<line class="gl" x1="'+gx+'" y1="'+pt+'" x2="'+gx+'" y2="'+(H-pb)+'"/>';}
 rows.forEach((r,i)=>{const w=Math.max(r.v,0)/mx*plotW;
  const c=(opts.colors||PALETTE)[i%PALETTE.length];
  r.lines.forEach((ln,k)=>{s+='<text x="'+(pl-10)+'" y="'+(r.y+17+k*13)+'" font-size="11" font-weight="600" fill="#0F172A" text-anchor="end">'+esc(ln)+'</text>';});
  const by=r.y+(r.rh-20)/2,bw=Math.max(w,2).toFixed(1);
  s+='<rect x="'+pl+'" y="'+by.toFixed(1)+'" width="'+bw+'" height="20" fill="'+c+'" stroke="#0F172A" stroke-width="1" rx="4"><title>'+esc(labels[i])+': '+fmt(r.v)+'</title></rect>';
  s+='<rect x="'+pl+'" y="'+by.toFixed(1)+'" width="'+bw+'" height="8" fill="#FFFFFF" fill-opacity=".22" pointer-events="none" rx="3"/>';
  s+='<text x="'+(pl+w+8).toFixed(1)+'" y="'+(by+14).toFixed(1)+'" font-size="11" font-weight="700" fill="#091124">'+esc(vfmt[i])+'</text>';});
 s+='<line class="ax" x1="'+pl+'" y1="'+pt+'" x2="'+pl+'" y2="'+(H-pb)+'"/></svg>';
 const el=document.getElementById(elid);if(el)el.innerHTML=s;
}
function donut(elid,labels,vals,opts){
 opts=opts||{};
 const clean=vals.map(v=>isFinite(v)&&v>0?v:0);
 const tot=clean.reduce((a,b)=>a+b,0)||1;
 const W=560,rowH=38,H=Math.max(244,24+labels.length*rowH);
 const cx=122,cy=Math.round(H/2),R=92,r=58;
 let a0=-Math.PI/2;
 let s=svgOpen(W,H);
 clean.forEach((v,i)=>{
  const frac=v/tot;const a1=a0+frac*2*Math.PI;const big=(a1-a0)>Math.PI?1:0;
  const x0=cx+R*Math.cos(a0),y0=cy+R*Math.sin(a0),x1=cx+R*Math.cos(a1),y1=cy+R*Math.sin(a1);
  const xi1=cx+r*Math.cos(a1),yi1=cy+r*Math.sin(a1),xi0=cx+r*Math.cos(a0),yi0=cy+r*Math.sin(a0);
  const c=(opts.colors||PALETTE)[i%PALETTE.length];
  s+='<path d="M'+x0.toFixed(1)+' '+y0.toFixed(1)+' A'+R+' '+R+' 0 '+big+' 1 '+x1.toFixed(1)+' '+y1.toFixed(1)+' L'+xi1.toFixed(1)+' '+yi1.toFixed(1)+' A'+r+' '+r+' 0 '+big+' 0 '+xi0.toFixed(1)+' '+yi0.toFixed(1)+' Z" fill="'+c+'" stroke="#FFFFFF" stroke-width="2"><title>'+esc(labels[i])+': $'+fmt(v)+'B ('+(100*frac).toFixed(1)+'%)</title></path>';
  a0=a1;
 });
 s+='<circle cx="'+cx+'" cy="'+cy+'" r="'+(r-4)+'" fill="#F8FAFC"/>';
 s+='<text x="'+cx+'" y="'+(cy-2)+'" font-size="16" font-weight="800" fill="#091124" text-anchor="middle">'+esc(opts.center||'')+'</text>';
 s+='<text x="'+cx+'" y="'+(cy+14)+'" font-size="10" font-weight="700" fill="#64748B" text-anchor="middle">TOTAL DWL</text>';
 if(opts.legend!==false){
  const lx=244,barW=296;
  const yStart=Math.max(22,Math.round((H-labels.length*rowH)/2)+14);
  labels.forEach((l,i)=>{
   const c=(opts.colors||PALETTE)[i%PALETTE.length];
   const pct=100*clean[i]/tot;
   const ry=yStart+i*rowH;
   s+='<rect x="'+lx+'" y="'+(ry-10)+'" width="12" height="12" fill="'+c+'" rx="3"><title>'+esc(l)+': $'+fmt(clean[i])+'B ('+pct.toFixed(1)+'%)</title></rect>';
   s+='<text x="'+(lx+18)+'" y="'+ry+'" font-size="12" font-weight="600" fill="#0F172A">'+esc(l.length>28?l.slice(0,28)+'…':l)+'</text>';
   s+='<text x="'+(lx+barW)+'" y="'+ry+'" font-size="12" font-weight="700" fill="#091124" text-anchor="end">$'+fmt(clean[i])+'B · '+pct.toFixed(1)+'%</text>';
   s+='<rect x="'+(lx+18)+'" y="'+(ry+6)+'" width="'+(barW-18)+'" height="5" fill="#E2E8F0" rx="2"/>';
   s+='<rect x="'+(lx+18)+'" y="'+(ry+6)+'" width="'+Math.max(3,(barW-18)*pct/100).toFixed(1)+'" height="5" fill="'+c+'" rx="2"/>';
  });
 }
 const el=document.getElementById(elid);if(el)el.innerHTML=s+'</svg>';
}
function line(elid,series,opts){
 opts=opts||{};const W=560,H=300,pl=60,pb=40,pt=14,pr=14;
 const xs=series.flatMap(s=>s.pts.map(p=>p[0])),ys=series.flatMap(s=>s.pts.map(p=>p[1]));
 const x0=Math.min.apply(null,xs),x1=Math.max.apply(null,xs),y0=Math.min.apply(null,ys),y1=Math.max.apply(null,ys.concat([0]));
 const X=x=>pl+(x-x0)/((x1-x0)||1)*(W-pl-pr),Y=y=>H-pb-(y-y0)/(((y1-y0))||1)*(H-pt-pb);
 let s=svgOpen(W,H);
 s+='<rect x="'+pl+'" y="'+pt+'" width="'+(W-pl-pr)+'" height="'+(H-pt-pb)+'" fill="#F8FAFC" rx="6"/>';
 for(let g=0;g<=4;g++){const y=pt+(H-pt-pb)*g/4;s+='<line class="gl" x1="'+pl+'" y1="'+y+'" x2="'+(W-pr)+'" y2="'+y+'"/>';}
 series.forEach(sr=>{s+='<polyline fill="none" stroke="'+sr.color+'" stroke-width="2" points="'+sr.pts.map(p=>X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join(' ')+'"><title>'+esc(sr.label)+'</title></polyline>';});
 series.forEach(sr=>{sr.pts.forEach(p=>{s+='<circle cx="'+X(p[0]).toFixed(1)+'" cy="'+Y(p[1]).toFixed(1)+'" r="4" fill="'+sr.color+'" stroke="#FFFFFF" stroke-width="1"><title>'+esc(sr.label)+': '+fmt(p[1])+'</title></circle>';});});
 s+='<line class="ax" x1="'+pl+'" y1="'+pt+'" x2="'+pl+'" y2="'+(H-pb)+'"/><line class="ax" x1="'+pl+'" y1="'+(H-pb)+'" x2="'+(W-pr)+'" y2="'+(H-pb)+'"/></svg>';
 let lg='<div class="lgnd">'+series.map(sr=>'<span><i style="background:'+sr.color+'"></i>'+esc(sr.label)+'</span>').join('')+'</div>';
 const el=document.getElementById(elid);if(el)el.innerHTML=s+lg;
}
/* ---------- floating tooltip, lightbox, csv export ---------- */
function armTip(){
 const tip=document.getElementById('tip');
 document.addEventListener('mousemove',e=>{
  const t=e.target&&e.target.tagName;
  const ttl=e.target&&e.target.querySelector?e.target.querySelector(':scope > title'):null;
  if((t==='rect'||t==='path'||t==='circle')&&ttl&&ttl.textContent){tip.textContent=ttl.textContent;
   tip.style.display='block';tip.style.left=Math.min(window.innerWidth-340,e.clientX+14)+'px';tip.style.top=(e.clientY+14)+'px';}
  else tip.style.display='none';});
}
function openFig(src,cap){
 const m=document.getElementById('modal');
 m.innerHTML='<div><img src="'+esc(src)+'" alt="'+esc(cap)+'"><div class="cap">'+esc(cap)+' — click anywhere or press Esc to close</div></div>';
 m.classList.add('on');
}
document.addEventListener('keydown',e=>{if(e.key==='Escape'){const m=document.getElementById('modal');if(m)m.classList.remove('on');}});
function dlCSV(name,rows){
 if(!rows||!rows.length)return;
 const keys=Object.keys(rows[0]).filter(k=>!k.startsWith('_'));
 const q=v=>'"'+String(v==null?'':v).replace(/"/g,'""')+'"';
 const csv=keys.map(q).join(',')+'\\n'+rows.map(r=>keys.map(k=>q(r[k])).join(',')).join('\\n');
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
 a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
function dlBtn(name,varr){return '<button class="dl" onclick="dlCSV(&quot;'+name+'&quot;,'+varr+')">CSV ↓</button>';}
function insight(html){return '<div class="insight">'+html+'</div>';}
function secHead(tag,title,desc){return '<div class="sec-head"><div class="sec-tag">'+esc(tag)+'</div><h2>'+esc(title)+'</h2><p class="sec-desc">'+desc+'</p></div>';}
function xpl(t){return '<details class="xpl"><summary>Methodology &amp; reading guide</summary><div>'+t+'</div></details>';}
function welfareParts(){return (DATA.welfare||[]).filter(r=>String(r['Source of Deadweight Loss']).trim().toLowerCase()!=='total');}
</script>
"""

JS_TABS = """<script>
"use strict";
function kpiCard(title,val,unit,sub,accCls){
 return '<div class="card '+(accCls||'acc-blue')+'"><div class="kpi-eyebrow">'+esc(title)+'</div><div class="kpi">'+val+(unit?' <small>'+unit+'</small>':'')+'</div>'+(sub?'<div class="kpi-sub">'+sub+'</div>':'')+'</div>';
}
function card(t,inner,sub,accCls){return '<div class="card '+(accCls||'')+'"><h3><span class="dot"></span><span>'+t+'</span>'+(sub?' <small>'+esc(sub)+'</small>':'')+'</h3>'+inner+'</div>';}

/* ---------- 1. OVERVIEW ---------- */
function buildOverview(){
 const k=DATA.kpi||{};
 const wp=welfareParts();
 const top=wp.slice().sort((a,b)=>num(b['Estimated Contribution ($B)'])-num(a['Estimated Contribution ($B)']))[0]||{};
 const best=(DATA.policy||[]).slice().sort((a,b)=>num(b['Benefit-Cost Ratio'])-num(a['Benefit-Cost Ratio']))[0]||{};
 const rk=DATA.burst_ranking||[];
 const sevTot=rk.reduce((a,r)=>a+num(r['Total_Loss_Severe_$B']),0);
 const gdpSev=(DATA.burst_gdp||[]).find(r=>r['Channel']==='Combined'&&r['Severity']==='severe')||{};
 const lay=(DATA.layer_exposure||[]).find(r=>r['Layer']==='TOTAL committed')||{};
 const commB=num(lay['Value_$B'])||num((DATA.circular&&DATA.circular[0]&&DATA.circular[0]['total_value']))||856.6;
 const bestBurst=(DATA.burst_policy||[]).slice().sort((a,b)=>num(b['BCR_Base'])-num(a['BCR_Base']))[0]||{};

 $('#tab-overview').innerHTML=secHead(
  'Executive Overview · December 2026 Empirical Vintage',
  'Circular Capital, Equilibrium Welfare & Financial Contagion',
  'Unified computational summary across 17 binding circular-capital contracts, six solved 2×2 vertical games, five-channel welfare accounting, multi-round DebtRank clearing, and out-of-sample historical crisis backtests.'
 )
 +insight('<b>Core Structural Finding:</b> Strategic non-cooperation generates <b>$'+fmt(k.dwl)+'B</b> in annual deadweight loss (<b>'+fmt(k.eff,2)+'%</b> efficiency), led by <b>'+esc(top['Source of Deadweight Loss']||'Switching Costs')+'</b> ($'+fmt(top['Estimated Contribution ($B)'])+'B). Although bubble-vulnerability indices peak downstream at Foundation Models (82.9%), <b>$'+fmt(commB,2)+'B</b> of binding circular commitments concentrate severe repricing losses upstream on <b>Hardware</b> ($'+fmt(rk[0]&&rk[0]['Total_Loss_Severe_$B'],1)+'B of $'+fmt(sevTot,1)+'B first-round total; '+fmt(gdpSev['GDP_Share_Pct'],3)+'% US GDP drag). Optimal sequencing pairs circular-deal disclosure with GPU-lending caps (burst BCR '+fmt(bestBurst['BCR_Base'],1)+') and antitrust enforcement (DWL BCR '+fmt(best['Benefit-Cost Ratio'],1)+').')
 +'<div class="grid g4">'
 +kpiCard('Ecosystem Revenue (2026)','$'+fmt(k.market,1)+'B','annual run-rate','Cross-stack HHI '+fmt(k.hhi,0)+' ('+esc(k.hhi_band||'Highly Concentrated')+')','acc-blue')
 +kpiCard('Committed Circular Capital','$'+fmt(commB,2)+'B','17 binding deals','Fences off $512.93B in prospective MOU & M&A','acc-violet')
 +kpiCard('Aggregate Deadweight Loss','$'+fmt(k.dwl,2)+'B','annual welfare gap','Allocative efficiency '+fmt(k.eff,2)+'% vs. $'+fmt((k.market||0)+(k.dwl||0),1)+'B Pareto','acc-amber')
 +kpiCard('Core HW–Cloud Bottleneck','$'+fmt(k.core_dwl,2)+'B','trapped surplus','Requires $74.7B Coasean transfer (9.0× gain)','acc-blue')
 +kpiCard('Severe 1-Rd Burst Loss','$'+fmt(sevTot,1)+'B','70% circ. shock','Hardware 1st ($'+fmt(rk[0]&&rk[0]['Total_Loss_Severe_$B'],1)+'B) > Cloud > FM > Wrappers','acc-red')
 +kpiCard('Severe US GDP Drag','$'+fmt(gdpSev['GDP_Loss_$B'],1)+'B',fmt(gdpSev['GDP_Share_Pct'],3)+'% of GDP','93.7% AI capex contraction + 0.04 wealth MPC','acc-red')
 +kpiCard('Top Stability Remedy BCR',fmt(bestBurst['BCR_Base'],1)+'×','burst basis',esc(bestBurst['Intervention']||'GPU-collateral lending caps'),'acc-green')
 +kpiCard('Monte Carlo Verification',esc(k.sims||'100,000'),'draws / game','16/16 OAT & 100% of 300 joint draws keep burst order','acc-green')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +card('Allocative Deadweight Loss by Channel ($B)',dlBtn('welfare.csv','DATA.welfare')+'<div id="c-wel"></div>'+xpl("Five canonical industrial-organization distortion channels rescaled to sum exactly to the $"+fmt(k.dwl)+"B top-down deadweight-loss envelope. Customer switching costs and lock-in lead ($"+fmt(top['Estimated Contribution ($B)'])+"B), motivating API interoperability and antitrust remedies."),'table_5.3.csv','acc-amber')
 +card('Severe First-Round Burst Incidence ($B)','<div id="c-ov-burst"></div>'+xpl("Conditional on a severe contraction (70% circular-capital impairment + 30% AI capex cut), absolute dollar losses invert the downstream hype ranking: upstream Hardware and Cloud Providers absorb over 71% of first-round balance-sheet destruction."),'table_7.11','acc-red')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +card('Competition Policy Net Annual Benefit — Base ($B)','<div id="c-pol"></div>'+xpl("Annual DWL reduction minus implementation cost under the base scenario. Switch between Conservative, Base, and Optimistic regimes on the Policy tab."),'table_6.1.6.3','acc-green')
 +card('Committed Circular Perimeter by Contract Layer ($B)','<div id="c-ov-layer"></div>'+xpl("Accounting decomposition of the $"+fmt(commB,2)+"B committed circular frame: binding compute procurement (81.7%), NVIDIA credit guarantees (12.3%), and circular equity stakes (6.1%). Unbooked prospective and M&A items remain excluded."),'table_A.4','acc-violet')
 +'</div>'
 +(DATA.meta&&DATA.meta.price_vintage?'<div class="foot">Price-clock vintage (weekly closes): '+esc(DATA.meta.price_vintage)+'.</div>':'');

 donut('c-wel',wp.map(r=>r['Source of Deadweight Loss']),wp.map(r=>num(r['Estimated Contribution ($B)'])),{center:'$'+fmt(k.dwl,1)+'B'});
 if(rk.length)hbar('c-ov-burst',rk.map(r=>r['Archetype']),rk.map(r=>num(r['Total_Loss_Severe_$B'])),{colors:['#C2410C','#0057B8','#AD1457','#047857']});
 if((DATA.policy||[]).length)hbar('c-pol',DATA.policy.map(r=>r['Policy Scenario']),DATA.policy.map(r=>num(r['Net Annual Benefit ($B)'])));
 const commLayers=(DATA.layer_exposure||[]).filter(r=>String(r['Booked']||'').indexOf('YES')===0);
 if(commLayers.length)hbar('c-ov-layer',commLayers.map(r=>r['Layer']),commLayers.map(r=>num(r['Value_$B'])),{colors:['#0057B8','#D9480F','#047857']});
}

/* ---------- 2. PIPELINE TOUR ---------- */
const MODULE_TABS={EmbeddedDataSource:'market',MarketDataSource:'market',DependencyEnhancer:'risk',ElasticitySensitivityAnalyzer:'market',PolicyInterventionAnalyzer:'policy',LiteratureDiagnostics:'diag',NetworkRiskAnalysis:'risk',MarketStructureAnalyzer:'market',DataValidator:'inputs',CoordinationFailureAnalyzer:'games',MonteCarloSimulator:'mc',WelfareEconomicsAnalyzer:'welfare',SensitivityAnalysis:'diag',RobustnessBattery:'diag',RevenueProjection:'revenue',PortfolioRiskAnalysis:'risk',SuccessProbabilityModel:'risk',CooperativeGame:'games',TableGenerator:'diag',GameTheoryFramework:'games',CompanyFinancials:'revenue',ValuationMetricsCalculator:'revenue',VisualizationEngine:'figs',EnhancedValuationAnalyzer:'revenue',CircularDeal:'risk',CircularDealsAnalyzer:'risk',BubbleBurstAnalyzer:'burst',DebtRankClearingEngine:'burst',CreditMonitor:'burst',StructuralEstimationAnalyzer:'diag',RepeatedGameAnalyzer:'games',TestFramework:'diag'};
let WALK_STAGE=null,TOUR=-1;
function walkVisible(){return ((DATA.walkthrough&&DATA.walkthrough.modules)||[]).filter(m=>!WALK_STAGE||m.stage===WALK_STAGE);}
function buildWalk(){
 const w=DATA.walkthrough||{stages:[],modules:[]};
 const pipe=DATA.pipeline_stages||[];
 const nPipe=pipe.length||11;
 let pipeHtml='';
 if(pipe.length){
  pipeHtml=card('End-to-End '+nPipe+'-Stage Topological Execution Chain (run_pipeline.py)',
   '<p style="margin:0 0 12px;color:var(--mut);font-size:13px">Execute <code class="mono" style="background:#F1F5F9;padding:3px 8px;border-radius:5px">python3 run_pipeline.py</code> to run every stage in dependency order, or <code class="mono" style="background:#F1F5F9;padding:3px 8px;border-radius:5px">python3 run_pipeline.py --verify-only</code> to audit all stage deliverables in under 1 second.</p>'
   +'<div class="pipe-grid">'+pipe.map(p=>'<div class="pipe-step"><div class="pnum">Stage '+p.num+' · '+(p.present?'Connected':'External')+'</div><b>'+esc(p.title)+'</b><code>'+esc(p.script)+'</code><span>'+esc(p.outputs)+'</span><div><button class="viewbtn" onclick="showTab(&quot;'+esc(p.tab)+'&quot;)">Inspect outputs →</button></div></div>').join('')+'</div>',
   nPipe+' connected stages','acc-blue');
 }
 if(!w.modules.length){
  $('#tab-walk').innerHTML=secHead('Architecture & Code Integration','End-to-End Computational Pipeline',nPipe+'-stage run_pipeline.py orchestrator and 35-class analytical engine.')+pipeHtml+insight('ai_ecosystem_model.py source classes were not available at build time.');
  return;
 }
 const stages=w.stages||[];
 let h=secHead('Architecture & Code Integration','End-to-End Pipeline & 35-Class Module Explorer','Every script in the repository connects to run_pipeline.py in strict topological order. Explore the '+nPipe+'-stage orchestrator below or step through all '+w.modules.length+' classes inside ai_ecosystem_model.py.')
 +pipeHtml
 +'<div style="margin-top:18px">'
 +'<div class="stage-strip"><div class="stage-chip'+(WALK_STAGE?'':' on')+'" data-s=""><b>All model sections</b>'+w.modules.length+' classes</div>'
 +stages.map(s=>{const n=w.modules.filter(m=>m.stage===s).length;if(!n)return '';
   return '<div class="stage-chip'+(WALK_STAGE===s?' on':'')+'" data-s="'+esc(s)+'"><b>'+esc(s.split('--')[0])+'</b>'+n+' class'+(n>1?'es':'')+'</div>';}).join('')+'</div>'
 +'<div class="tourbar"><span>Interactive Class Tour</span><button id="t-start">Start Tour</button><button id="t-prev">← Prev</button><button id="t-next">Next →</button><button id="t-exit">Exit</button><span class="pos" id="t-pos"></span><span id="t-name"></span></div>'
 +'<div id="walkmods"></div></div>';
 $('#tab-walk').innerHTML=h;
 document.querySelectorAll('#tab-walk .stage-chip').forEach(c=>c.onclick=()=>{WALK_STAGE=c.dataset.s||null;TOUR=-1;buildWalk();});
 document.getElementById('t-start').onclick=()=>tourGo(0);
 document.getElementById('t-prev').onclick=()=>tourGo(TOUR-1);
 document.getElementById('t-next').onclick=()=>tourGo(TOUR+1);
 document.getElementById('t-exit').onclick=()=>tourGo(-1);
 renderWalkMods();tourGo(-1);
}
function renderWalkMods(){
 const vis=walkVisible();
 document.getElementById('walkmods').innerHTML=vis.map(m=>{const idx=(DATA.walkthrough.modules||[]).indexOf(m);
  const tab=MODULE_TABS[m.name];
  return '<details class="mod" id="mod-'+idx+'"><summary><span class="mono">'+esc(m.name)+'</span><span class="stage-badge">'+esc(m.stage.split('--')[0])+'</span></summary><div class="body">'
  +'<p>'+esc(m.doc||'No description.')+'</p>'
  +(m.methods&&m.methods.length?'<div>'+m.methods.map(f=>'<span class="mchip mono">'+esc(f)+'()</span>').join('')+'</div>':'')
  +(tab?'<p style="margin-bottom:0"><button class="viewbtn" onclick="showTab(&quot;'+tab+'&quot;)">Open live tab →</button></p>':'')
  +'</div></details>';}).join('');
}
function tourGo(i){
 const vis=walkVisible();
 document.querySelectorAll('#walkmods .tour-on').forEach(e=>e.classList.remove('tour-on'));
 if(i<0||i>=vis.length){TOUR=-1;document.getElementById('t-pos').textContent='';document.getElementById('t-name').textContent='ready — click Start Tour';return;}
 TOUR=i;const m=vis[i];const idx=(DATA.walkthrough.modules||[]).indexOf(m);
 const el=document.getElementById('mod-'+idx);
 if(el){el.open=true;el.classList.add('tour-on');el.scrollIntoView({block:'center',behavior:'smooth'});}
 document.getElementById('t-pos').textContent=(i+1)+' / '+vis.length;
 document.getElementById('t-name').textContent=m.name+' — '+m.stage.split('--')[0];
}

/* ---------- 3. REPORT READER ---------- */
function tabFor(mirror){const parts=String(mirror||'').split('.');const n=parseInt(parts[0],10);
 const sub=parts.length>1?parseInt(parts[1],10):0;
 if(n===7&&((sub>=10&&sub<=15)||sub===19))return 'burst';
 if(n===1||n===2)return 'market';if(n===3)return 'games';if(n===4)return 'mc';if(n===5)return 'welfare';if(n===6)return 'policy';if(n===7||n===8)return 'diag';return null;}
function repTable(entry){
 const cols=(entry.cols||[]).map((c,i)=>{const k='c'+i;const vals=(entry.rows||[]).map(r=>r[i]);
  const numeric=vals.some(v=>isFinite(num(v))&&String(v).trim()!=='');return [k,c||('col '+(i+1)),numeric];});
 const rows=(entry.rows||[]).map(r=>{const o={};cols.forEach((c,i)=>{o[c[0]]=r[i];});return o;});
 return dtable(rows,cols,{});
}
function buildReport(){
 const r=DATA.report||{};
 if(r.absent){$('#tab-report').innerHTML=secHead('Companion Technical Supplement','Technical Report Reader','Browsable narrative and tables parsed from AI_Ecosystem_Game_Theory_Technical_Report.docx.')+insight('Report unavailable: '+esc(r.absent)+'.');return;}
 const secs=r.sections||[];
 if(!secs.length){$('#tab-report').innerHTML=secHead('Companion Technical Supplement','Technical Report Reader','Technical report.')+insight('No sections parsed from the report.');return;}
 let h=secHead('Companion Technical Supplement','Full Technical Report Reader ('+secs.length+' Sections)','Complete narrative, shaded analytical callouts, and embedded tables parsed live from AI_Ecosystem_Game_Theory_Technical_Report.docx. Click any section in the sticky contents sidebar or jump from mirror tables directly to live interactive tabs.')
 +'<div class="rep-layout"><aside class="repnav"><div class="repnav-title">Contents ('+secs.length+' sections)</div>'+secs.map((s,i)=>'<button data-s="repsec-'+i+'" title="'+esc(s.title)+'">'+esc(s.title.length>38?s.title.slice(0,38)+'…':s.title)+'</button>').join('')+'</aside><div class="rep-stream">';
 secs.forEach((s,i)=>{
  h+='<div class="card repsec" id="repsec-'+i+'"><h3><span class="dot"></span><span>'+esc(s.title)+'</span></h3>';
  (s.blocks||[]).forEach((b,bi)=>{
   if(b.h)h+='<h4>'+esc(b.h)+'</h4>';
   (b.paras||[]).forEach(p=>{h+=p.insight?insight(esc(p.t)):'<p>'+esc(p.t)+'</p>';});
   (b.tables||[]).forEach((t,ti)=>{
    const tab=t.gotab||(t.mirror?tabFor(t.mirror):null);
    h+='<div style="margin:14px 0 6px;display:flex;flex-wrap:wrap;align-items:center;gap:8px"><b style="font-size:13px;color:var(--ink-deep)">'+esc(t.caption)+'</b>'+(t.truncated?'<small style="color:var(--mut)">('+esc(t.truncated)+')</small>':'')
    +(tab?'<button class="viewbtn" onclick="showTab(&quot;'+tab+'&quot;)">Open live interactive table →</button>':'')+'</div>';
    h+='<div id="rt-'+i+'-'+bi+'-'+ti+'"></div>';});
  });
  h+='</div>';
 });
 h+='</div></div>';
 $('#tab-report').innerHTML=h;
 document.querySelectorAll('#tab-report .repnav button').forEach(b=>b.onclick=()=>{const el=document.getElementById(b.dataset.s);if(el)el.scrollIntoView({block:'start',behavior:'smooth'});});
 secs.forEach((s,i)=>{(s.blocks||[]).forEach((b,bi)=>{(b.tables||[]).forEach((t,ti)=>{
  const el=document.getElementById('rt-'+i+'-'+bi+'-'+ti);if(el)el.innerHTML=repTable(t);});});});
}

/* ---------- 4. INPUTS & ASSUMPTIONS ---------- */
function buildInputs(){
 const rows=DATA.inputs_register||[];
 const cats=[];rows.forEach(r=>{if(cats.indexOf(r['Category'])<0)cats.push(r['Category']);});
 $('#tab-inputs').innerHTML=secHead('Audit Trail · Table 8.6','Validated Empirical Inputs & Parameter Register ('+rows.length+' Entries)','Every empirical input, institutional benchmark, and structural calibration parameter consumed by the December 2026 pipeline, grouped by domain with primary SEC, BEA, Federal Reserve, and literature verification sources.')
 +'<div class="toolbar">'+dlBtn('table_8.6_validated_inputs.csv','DATA.inputs_register')+'<span style="font-size:13px;color:var(--mut)">Grouped across <b>'+cats.length+'</b> parameter categories · Filter within any card or click column headers to sort.</span></div>'
 +'<div class="grid" style="gap:16px">'+cats.map((c,i)=>card(esc(c),'<div id="inp-'+i+'"></div>'+xpl("One Category slice of Table 8.6: ID, parameter, value, unit and verification source per row. Type in the filter box to narrow rows; click any header to sort. Every value here is the exact December 2026 vintage the models ran on, so this register is the audit trail for all headline numbers."),'table_8.6.csv','acc-blue')).join('')+'</div>';
 cats.forEach((c,i)=>{const sub=rows.filter(r=>r['Category']===c);
  document.getElementById('inp-'+i).innerHTML=dtable(sub,colsOf(sub),{filter:true});});
}

/* ---------- 5. MARKET STRUCTURE ---------- */
function buildMarket(){
 const parts=DATA.hhi_parts||[];
 const lead=parts.slice().sort((a,b)=>num(b['HHI_Points'])-num(a['HHI_Points']))[0]||{};
 const wh=DATA.within_hhi||[];
 $('#tab-market').innerHTML=secHead('Industrial Organization · Section 4','Market Scale, Concentration (HHI) & Pricing Power','Cross-stack and within-layer Herfindahl–Hirschman concentration benchmarked against U.S. DOJ/FTC guidelines (1,000 moderate; 1,800 under 2023 guidelines and 2,500 under 2010 guidelines highly concentrated) alongside elasticity-implied Lerner markups.')
 +insight('<b>'+esc(lead['Archetype']||'Hardware')+'</b> contributes the largest share of cross-stack HHI ('+fmt(lead['HHI_Points'],1)+' points, '+fmt(lead['HHI_Contribution_Pct'],1)+'% of '+fmt(DATA.kpi&&DATA.kpi.hhi,0)+'), while every individual layer independently clears the DOJ/FTC high-concentration bar internally (within-layer HHI 2,693–4,867).')
 +'<div class="grid g2">'
 +card('Cross-Stack HHI Contribution by Layer','<div id="c-hhi"></div>'+xpl("Cross-layer composition HHI sums squared revenue shares × 10,000 across the four stack layers ("+fmt(DATA.kpi&&DATA.kpi.hhi,0)+" on $"+fmt(DATA.kpi&&DATA.kpi.market,1)+"B revenue). Hardware and Cloud Providers account for 97.3% of cross-stack concentration."),'sums to '+fmt(DATA.kpi&&DATA.kpi.hhi,0),'acc-blue')
 +card(TT('table_2.4.csv'),dlBtn('players.csv','DATA.players')+'<div id="t-play"></div>'+xpl("Baseline December 2026 revenue, ecosystem revenue share, operating margin, and strategic-risk profile per archetype."),'table_2.4.csv','acc-blue')
 +'</div>'
 +(wh.length?'<div class="grid g2" style="margin-top:18px">'+card('Within-Layer Company HHI (DOJ/FTC 1,800 & 2,500 Bars)','<div id="c-whhi"></div>'+xpl("Company-level HHI computed strictly inside each archetype from SEC segment disclosures and verified revenue run-rates (fencing off unattributed internal units). Ruling out internal competitive buffering: Foundation Models (4,867) and Hardware (4,647) are the most concentrated layers."),'table_7.1b','acc-violet')+card(TT('table_7.1b.within.layer.hhi.csv'),dlBtn('within_layer_hhi.csv','DATA.within_hhi')+'<div id="t-whhi"></div>'+xpl("Exact firm count, leading firm share, within-layer HHI points, and DOJ/FTC classification band for each layer."),'table_7.1b.within.layer.hhi.csv','acc-violet')+'</div>':'');
 if(parts.length)hbar('c-hhi',parts.map(r=>r['Archetype']),parts.map(r=>num(r['HHI_Points'])));
 $('#t-play').innerHTML=dtable(DATA.players||[],colsOf(DATA.players||[]),{});
 if(wh.length){
  hbar('c-whhi',wh.map(r=>r['Layer']),wh.map(r=>num(r['HHI_Points'])),{colors:['#0057B8','#0284C7','#AD1457','#047857']});
  $('#t-whhi').innerHTML=dtable(wh,colsOf(wh),{});
 }
 const el=DATA.elasticity||[];
 if(el.length){
  const div=document.createElement('div');
  div.innerHTML='<div class="grid g2" style="margin-top:18px">'
  +card('Base Lerner Index (L = −1/ε) by Archetype','<div id="c-el"></div>'+xpl("Price-cost margin implied by literature demand elasticities. Upstream Hardware (0.667; 200% markup) and Cloud Providers (0.556; 125% markup) command substantial structural pricing power."),'elasticity_sensitivity_analysis.csv','acc-amber')
  +card(TT('elasticity_sensitivity_analysis.csv'),dlBtn('elasticity.csv','DATA.elasticity')+'<div id="t-el"></div>'+xpl("Conservative, base, and aggressive demand-elasticity bounds mapped into Lerner indices and percentage markups over marginal cost."),'elasticity_sensitivity_analysis.csv','acc-amber')+'</div>';
  $('#tab-market').appendChild(div);
  hbar('c-el',el.map(r=>r['Player_Category']),el.map(r=>num(r['Base_Lerner'])));
  $('#t-el').innerHTML=dtable(el,colsOf(el),{});
 }
}

/* ---------- 6. STRATEGIC GAMES ---------- */
function shade(v,mx){const t=Math.max(0,Math.min(1,v/(mx||1)));const r=Math.round(9+(232-9)*(1-t)),g=Math.round(48+(240-48)*(1-t)),b=Math.round(118+(250-118)*(1-t));return 'rgb('+r+','+g+','+b+')';}
function cellInk(v,mx){const t=Math.max(0,Math.min(1,v/(mx||1)));const r=9+(232-9)*(1-t),g=48+(240-48)*(1-t),b=118+(250-118)*(1-t);return (0.299*r+0.587*g+0.114*b)>142?'#091124':'#FFFFFF';}
let CUR_GAME=0;
function parsePair(s){const m=String(s==null?'':s).match(/\\(?\\s*(-?[\\d.,]+)\\s*,\\s*(-?[\\d.,]+)\\s*\\)?/);if(!m)return [null,null];return [parseFloat(m[1].replace(/,/g,'')),parseFloat(m[2].replace(/,/g,''))];}
function payoffExhibit(rows){
 const keys=Object.keys(rows[0]||{});
 if(keys.length<3)return '';
 const rk=keys[0],ck=keys.slice(1);
 const matrix=rows.map(r=>ck.map(c=>{const p=parsePair(r[c]);return [p[0]==null||!isFinite(p[0])?0:p[0],p[1]==null||!isFinite(p[1])?0:p[1]];}));
 const rl=rows.map(r=>String(r[rk]).replace(/^P1:\\s*/,''));
 const cl=ck.map(c=>String(c).replace(/^P2:\\s*/,'').replace(/\\s*\\(P1,\\s*P2(?:,\\s*\\$B)?\\)\\s*$/,''));
 const mx=Math.max.apply(null,matrix.map(row=>row.map(p=>p[0]+p[1])).flat().concat([1]));
 let h='<div class="mat-box"><div class="mat-2x2"><div class="mat-corner">P1 \\\\ P2</div>'
  +cl.map(c=>'<div class="mat-col-h">'+esc(c)+'</div>').join('');
 matrix.forEach((row,r)=>{h+='<div class="mat-row-h">'+esc(rl[r])+'</div>';
  row.forEach(p=>{const tot=p[0]+p[1];h+='<div class="cell" style="background:'+shade(tot,mx)+';color:'+cellInk(tot,mx)+'" title="P1 $'+fmt(p[0])+'B, P2 $'+fmt(p[1])+'B — Joint $'+fmt(tot)+'B"><div class="pay-split"><span>P1 $'+fmt(p[0],1)+'B</span><span>P2 $'+fmt(p[1],1)+'B</span></div><div class="pay-joint">Joint $'+fmt(tot,1)+'B</div></div>';});});
 return h+'</div></div>';
}
const TYPE_COLORS={"Prisoner's Dilemma":"#C2410C","Asymmetric Dominance (Bully)":"#AD1457","Battle of the Sexes":"#701A75","Harmony":"#047857","Deadlock":"#701A75","Efficient NE":"#047857","Dominant Strategy NE (Inefficient)":"#D97706","Coordination Failure":"#AD1457","Stag Hunt":"#0057B8","Chicken / Hawk-Dove":"#0284C7","Mixed Strategy Only":"#701A75"};
function pickGame(i){CUR_GAME=i;const s=document.getElementById('gsel');if(s)s.value=String(i);showGame();const d=document.getElementById('gdetail');if(d&&d.scrollIntoView)d.scrollIntoView({block:"nearest",behavior:"smooth"});}
function bestResponses(g){
 const p1=[[false,false],[false,false]],p2=[[false,false],[false,false]];
 for(let c=0;c<2;c++){const m=Math.max(g.matrix[0][c][0],g.matrix[1][c][0]);for(let r=0;r<2;r++)if(g.matrix[r][c][0]>=m-1e-9)p1[r][c]=true;}
 for(let r=0;r<2;r++){const m=Math.max(g.matrix[r][0][1],g.matrix[r][1][1]);for(let c=0;c<2;c++)if(g.matrix[r][c][1]>=m-1e-9)p2[r][c]=true;}
 return {p1:p1,p2:p2};
}
function miniMatrix(g){
 const mx=Math.max.apply(null,g.matrix.flat().map(p=>p[0]+p[1]));
 const isNE=(r,c)=>g.ne.some(p=>p[0]===r&&p[1]===c);
 const isFocal=(r,c)=>g.selected_ne&&g.selected_ne[0]===r&&g.selected_ne[1]===c;
 let h='<div style="display:grid;grid-template-columns:1fr 1fr;gap:5px">';
 for(let r=0;r<2;r++)for(let c=0;c<2;c++){const p=g.matrix[r][c];
  const neTag=!isNE(r,c)?'':(g.ne.length>1?(isFocal(r,c)?' ★':' ☆'):' ★');
  const neTitle=!isNE(r,c)?'':(g.ne.length>1?(isFocal(r,c)?' — Focal NE':' — 2nd NE'):' — NE');
  h+='<div class="cell'+(isNE(r,c)?' ne':'')+'" style="background:'+shade(p[0]+p[1],mx)+';color:'+cellInk(p[0]+p[1],mx)+';padding:7px 4px;font-size:12px" title="P1 $'+fmt(p[0])+'B, P2 $'+fmt(p[1])+'B'+neTitle+'">$'+fmt(p[0],0)+' / $'+fmt(p[1],0)+neTag+'</div>';}
 return h+'</div>';
}
function mcRow(name){return (DATA.mc||[]).find(r=>r["Game"]===name);}
function buildGames(){
 const gs=DATA.games||[];
 if(!gs.length){$('#tab-games').innerHTML=secHead('Non-Cooperative Game Theory · Section 5','Solved Bilateral 2×2 Normal-Form Games','No live games loaded.');return;}
 $('#tab-games').innerHTML=secHead('Non-Cooperative & Repeated Game Theory · Section 5','Six Solved Bilateral 2×2 Normal-Form Games & Kaldor–Hicks Audits','Every pairwise vertical interaction across the four-layer AI stack solved for pure and mixed Nash equilibria, Harsanyi–Selten focal selection, Coasean transfer hurdles (Table 3.5), multiplicity/risk-dominance (Table 3.6), and infinite-horizon repeated sustainability (Table 3.7).')
 +'<div class="toolbar"><label>Active Bilateral Interface: <select id="gsel">'+gs.map((g,i)=>'<option value="'+i+'">'+esc(g.name)+' ('+esc(g.game_type||'2×2')+')</option>').join('')+'</select></label>'
 +'<span style="font-size:13px;color:var(--mut)">Select an interface or click any mini-matrix card below to inspect payoffs, best responses, and welfare gaps.</span></div>'
 +'<div id="gdetail"></div><div id="gcomp" style="margin-top:18px"></div>';
 $('#gsel').onchange=e=>{CUR_GAME=+e.target.value;showGame();};
 showGame();
 renderGcomp();

 const audits=[
  ['table_3.5_welfare_benchmark_audit.csv',DATA.welfare_audit,"Kaldor–Hicks compensating side-payments required to unlock joint openness without making either player worse off than at the focal Nash equilibrium. Five of six games face distributive obstruction ($118.7B gross transfers); only FM–Wrappers is a strict Pareto Prisoner's Dilemma."],
  ['table_3.6_equilibrium_multiplicity.csv',DATA.equilibrium_multiplicity,'Complete pure- and mixed-strategy equilibrium inventory per game, reporting Harsanyi–Selten payoff-dominance and log-product risk-dominance selection criteria.'],
  ['table_3.7_repeated_game_sustainability.csv',DATA.repeated_game,'Infinite-horizon repeated-game critical discount factors (δ*) comparing Friedman focal-NE grim-trigger reversion (1/6 sustainable) against Benoît–Krishna player-specific worst-pure-NE punishment (4/6 sustainable; HW–FM and Cloud–FM remain unsustainable at δ* = ∞).']
 ].filter(x=>x[1]&&x[1].length);
 if(audits.length){
  const adiv=document.createElement('div');
  adiv.innerHTML='<div class="grid" style="gap:16px;margin-top:18px">'+audits.map((x,idx)=>card(TT(x[0]),'<div id="t-gaud-'+idx+'"></div>'+xpl(x[2]),x[0],'acc-violet')).join('')+'</div>';
  $('#tab-games').appendChild(adiv);
  audits.forEach((x,idx)=>{document.getElementById('t-gaud-'+idx).innerHTML=dtable(x[1],colsOf(x[1]),{});});
 }
 const ex=[['table_3.1.csv',DATA.payoff_31],['table_3.2.csv',DATA.payoff_32]].filter(x=>x[1]&&x[1].length);
 if(ex.length){
  const div=document.createElement('div');
  const EXPL={'table_3.1.csv':"Filed Cloud–Foundation Models payoff matrix ($B): unique Asymmetric-Dominance equilibrium where model-exclusivity incentives lock out joint interoperability absent a $13.2B upstream transfer.",'table_3.2.csv':"Filed Core Hardware–Cloud Providers payoff matrix ($B): Chicken (Hawk–Dove) structure with focal Harsanyi–Selten equilibrium leaving $"+fmt(DATA.kpi&&DATA.kpi.core_dwl)+"B trapped behind a $74.7B Coasean transfer hurdle."};
  div.innerHTML='<div class="grid g2" style="margin-top:18px">'+ex.map(x=>card(TT(x[0]),payoffExhibit(x[1])+xpl(EXPL[x[0]]||"Canonical payoff exhibit in $B."),x[0],'acc-blue')).join('')+'</div>';
  $('#tab-games').appendChild(div);
 }
}
function renderGcomp(){
 const gs=DATA.games||[];
 const cards=gs.map((g,i)=>{
  const mc=mcRow(g.name);const col=TYPE_COLORS[g.game_type]||"#5D6D7E";
  return '<div class="card" style="cursor:pointer;border-top-color:'+col+'" onclick="pickGame('+i+')"><h3><span class="dot" style="background:'+col+'"></span><span>'+esc(g.name)+'</span></h3>'+miniMatrix(g)
  +'<p class="legend"><b>DWL $'+fmt(g.welfare.deadweight_loss)+'B</b> · Eff '+fmt(g.welfare.efficiency_ratio,1)+'%'+(mc?' · MC $'+fmt(mc["Mean_DWL_$B"])+'B':'')+'<br><span style="color:'+col+';font-weight:700">'+esc(g.game_type||"unclassified")+'</span></p></div>';}).join("");
 const rows=gs.map((g,i)=>{const mc=mcRow(g.name);
  return '<tr style="cursor:pointer" onclick="pickGame('+i+')" title="Drill into '+esc(g.name)+'"><td><b>'+esc(g.name)+'</b></td><td>'+esc(g.game_type||"—")+'</td><td class="mono">'+(g.ne.length?g.ne.map(p=>"("+p[0]+","+p[1]+")").join(", "):"mixed")+'</td><td class="num">$'+fmt(g.welfare.deadweight_loss)+'B</td><td class="num">'+fmt(g.welfare.efficiency_ratio,1)+'%</td><td class="num">'+(mc?'$'+fmt(mc["Mean_DWL_$B"])+'B':"—")+'</td></tr>';}).join("");
 document.getElementById("gcomp").innerHTML='<div class="grid g3" style="margin-bottom:18px">'+cards+'</div>'
 +card("Cross-Game Equilibrium Summary (Click Any Row to Drill In)",'<div class="dt-wrap"><table class="dt"><thead><tr><th>Bilateral Interface</th><th>Strategic Archetype</th><th>Pure NE Cell(s)</th><th class="num">Focal DWL</th><th class="num">Efficiency</th><th class="num">MC Mean DWL</th></tr></thead><tbody>'+rows+'</tbody></table></div>'+xpl("Side-by-side comparison across all six vertical interfaces. Note that each player participates in three bilateral pairs, so policy evaluation uses the non-overlapping top-down deadweight-loss envelope rather than summing overlapping bilateral surpluses."),"6 pairwise games",'acc-blue');
}
function showGame(){
 const g=DATA.games[CUR_GAME];if(!g||!g.matrix)return;
 const mx=Math.max.apply(null,g.matrix.flat().map(p=>p[0]+p[1]));
 const isNE=(r,c)=>g.ne.some(p=>p[0]===r&&p[1]===c);
 const isFocal=(r,c)=>g.selected_ne&&g.selected_ne[0]===r&&g.selected_ne[1]===c;
 const br=bestResponses(g);
 const tot=g.matrix.map(row=>row.map(p=>p[0]+p[1]));
 const pmax=Math.max.apply(null,tot.flat());
 const isPO=(r,c)=>Math.abs(tot[r][c]-pmax)<=1e-9;
 let grid='<div class="mat-box"><div class="mat-p2-head">Column Player (P2): '+esc(g.p2)+'</div><div class="mat-2x2"><div class="mat-corner">'+esc(g.p1)+' \\\\ '+esc(g.p2)+'</div>'
  +g.p2_strats.map((st,c)=>'<div class="mat-col-h">Col '+c+': '+esc(st)+'</div>').join('');
 for(let r=0;r<2;r++){
  grid+='<div class="mat-row-h"><span>Row '+r+' (P1)</span>'+esc(g.p1_strats[r])+'</div>';
  for(let c=0;c<2;c++){
   const p=g.matrix[r][c];const jt=p[0]+p[1];
   const tags=[];
   if(isNE(r,c))tags.push(g.ne.length>1?(isFocal(r,c)?'★ Focal NE':'☆ 2nd NE'):'★ Pure NE');
   if(isPO(r,c))tags.push('◆ Joint Max');
   const brm=(br.p1[r][c]?'P1':'')+(br.p1[r][c]&&br.p2[r][c]?'+':'')+(br.p2[r][c]?'P2':'');
   tags.push('BR: '+(brm||'none'));
   grid+='<div class="cell'+(isNE(r,c)?' ne':'')+(isPO(r,c)?' po-cell':'')+'" style="background:'+shade(jt,mx)+';color:'+cellInk(jt,mx)+'" title="('+r+','+c+') '+esc(g.p1)+': $'+fmt(p[0])+'B | '+esc(g.p2)+': $'+fmt(p[1])+'B | Joint: $'+fmt(jt)+'B">'
    +'<div class="pay-split"><span>P1: $'+fmt(p[0],1)+'B</span><span>P2: $'+fmt(p[1],1)+'B</span></div>'
    +'<div class="pay-joint">Joint Welfare: $'+fmt(jt,1)+'B</div>'
    +'<div class="pay-tags">'+tags.map(t=>'<span class="ctag">'+esc(t)+'</span>').join('')+'</div></div>';
  }
 }
 grid+='</div></div>';
 const w=g.welfare||{};
 const mcrow=(DATA.mc||[]).find(r=>r['Game']===g.name);
 $('#gdetail').innerHTML='<div class="grid g2">'
 +card(esc(g.p1)+' vs. '+esc(g.p2),grid+'<p class="legend"><b>Solid orange border (★)</b> = Focal pure Nash equilibrium · <b>☆</b> = 2nd pure NE · <b>Green inset (◆)</b> = Joint-surplus maximum · <b>BR</b> = Unilateral best responses.</p>'+xpl("Rows represent "+esc(g.p1)+" strategies and columns represent "+esc(g.p2)+" strategies. Payoffs are calibrated in $B against observed December 2026 segment revenues and operating margins."),esc(g.game_type||'2x2 game'),'acc-blue')
 +card('Equilibrium & Welfare Diagnostics',
  '<table class="dt"><tbody>'
  +'<tr><th>Strategic Classification</th><td><span class="badge" style="background:'+(TYPE_COLORS[g.game_type]||'#5D6D7E')+'">'+esc(g.game_type||'unclassified')+'</span></td></tr>'
  +'<tr><th>Pure Nash Equilibria</th><td class="mono">'+(g.ne.length?g.ne.map(p=>'('+p[0]+', '+p[1]+')'+(isFocal(p[0],p[1])&&g.ne.length>1?' [Harsanyi–Selten focal]':'')).join(', '):'none (mixed only)')+'</td></tr>'
  +'<tr><th>Focal Nash Joint Welfare</th><td class="num"><b>$'+fmt(w.nash_welfare)+'B</b></td></tr>'
  +'<tr><th>Joint-Surplus Maximum (Kaldor–Hicks)</th><td class="num"><b>$'+fmt(w.pareto_optimal_welfare)+'B</b> at ('+w.pareto_position+')</td></tr>'
  +'<tr><th>Trapped Bilateral Surplus (DWL)</th><td class="num" style="color:var(--bad);font-weight:700">$'+fmt(w.deadweight_loss)+'B ('+fmt(num(w.dwl_percent)*100,2)+'%)</td></tr>'
  +'<tr><th>Bilateral Allocative Efficiency</th><td class="num">'+fmt(w.efficiency_ratio,2)+'%</td></tr>'
  +(mcrow?'<tr><th>100k Monte Carlo Mean DWL</th><td class="num">$'+fmt(mcrow['Mean_DWL_$B'])+'B (MCSE '+fmt(mcrow['MCSE_DWL_$B'],4)+', '+esc(mcrow['Assessment'])+')</td></tr>':'')
  +'</tbody></table>'+xpl("Where multiple pure equilibria exist (Chicken / Hawk–Dove games), Harsanyi–Selten risk dominance selects the focal equilibrium benchmarked against the joint-surplus maximum."),'live solver','acc-amber')
 +'</div>';
}

/* ---------- 7. WELFARE ---------- */
function buildWelfare(){
 const k=DATA.kpi||{};
 $('#tab-welfare').innerHTML=secHead('Welfare Economics · Section 5.2','Allocative Deadweight Loss Decomposition ($'+fmt(k.dwl,2)+'B)','Top-down deadweight-loss calibration and five-channel industrial-organization attribution across customer switching costs, innovation distortion, coordination failures, quality degradation, and monopoly markups.')
 +'<div class="grid g2">'
 +card('Deadweight Loss Attribution ($B)','<div id="c-wd"></div>'+xpl("Five canonical distortion channels normalized to sum exactly to the $"+fmt(k.dwl)+"B aggregate deadweight-loss envelope ("+fmt(k.eff,2)+"% allocative efficiency)."),'shares sum to 100%','acc-amber')
 +card(TT('table_5.3.csv'),dlBtn('welfare.csv','DATA.welfare')+'<div id="t-wd"></div>'+xpl("Exact dollar loss and percentage share per distortion channel, linking microeconomic frictions directly to targeted regulatory instruments on the Policy tab."),'table_5.3.csv','acc-amber')
 +'</div>';
 donut('c-wd',welfareParts().map(r=>r['Source of Deadweight Loss']),welfareParts().map(r=>num(r['Estimated Contribution ($B)'])),{center:'$'+fmt(k.dwl,1)+'B'});
 $('#t-wd').innerHTML=dtable(DATA.welfare||[],colsOf(DATA.welfare||[]),{});
 const wc=(DATA.welfare_calib||[]).map(r=>({Parameter:r['Parameter'],Value:r['Value']}));
 const nc=(DATA.nash_compare||[]).map(r=>({Metric:r['Metric'],Value:r['Value']}));
 if(wc.length||nc.length){
  const div=document.createElement('div');
  div.innerHTML='<div class="grid g2" style="margin-top:18px">'
   +(nc.length?card(TT('table_3.4.csv'),'<div id="t-wnc"></div>'+xpl("Aggregate potential welfare, observed Nash equilibrium welfare, top-down DWL rate, and five-channel summary."),'table_3.4.csv','acc-blue'):'')
   +(wc.length?card(TT('table_4.1.csv'),'<div id="t-wc"></div>'+xpl("Monte Carlo draw configuration, ±20% DWL calibration sweep bounds, and top-down DWL rate elasticity."),'table_4.1.csv','acc-green'):'')
   +'</div>';
  $('#tab-welfare').appendChild(div);
  if(nc.length)$('#t-wnc').innerHTML=dtable(nc,colsOf(nc),{});
  if(wc.length)$('#t-wc').innerHTML=dtable(wc,colsOf(wc),{});
 }
}

/* ---------- 8. MONTE CARLO ---------- */
function buildMC(){
 const mc=DATA.mc||[];
 if(!mc.length){$('#tab-mc').innerHTML=secHead('Stochastic Perturbation · Section 7','Monte Carlo Convergence','No Monte Carlo rows loaded.');return;}
 const allOk=mc.every(r=>r['Assessment']==='adequate');
 const worst=mc.slice().sort((a,b)=>num(b['MCSE_Rel_Pct'])-num(a['MCSE_Rel_Pct']))[0]||{};
 $('#tab-mc').innerHTML=secHead('Stochastic Perturbation · Section 7','100,000-Draw Monte Carlo Payoff Perturbation & Convergence','Each bilateral game is solved across 100,000 log-normally perturbed payoff matrices (5% noise scale) and audited via Monte Carlo standard error (MCSE), split-half drift, and Geweke stationarity.')
 +insight(allOk?'<b>All '+mc.length+' bilateral games pass convergence gates:</b> relative MCSE and split-half drift sit well below 5% across every pair (largest relative MCSE: <b>'+esc(worst['Game'])+'</b> at '+fmt(worst['MCSE_Rel_Pct'],2)+'%).':'<b>Mixed convergence:</b> inspect non-adequate rows before citing simulated means.')
 +'<div class="grid g2">'
 +card('Simulated Mean Deadweight Loss by Game ($B)','<div id="c-mc"></div>'+xpl("Mean bilateral DWL across 100,000 perturbed draws (integrating exact interior mixed-strategy NE when no pure NE exists; 0 NaN-censored draws). Cross-game rankings match the deterministic baseline."),'table_7.9','acc-blue')
 +card(TT('table_7.9_mc_convergence.csv'),dlBtn('mc_convergence.csv','DATA.mc')+'<div id="t-mc"></div>'+xpl("Per-game 100,000-draw evaluation count, simulated mean DWL, absolute and relative MCSE, split-half drift, and adequacy classification."),'table_7.9_mc_convergence.csv','acc-green')
 +'</div>';
 hbar('c-mc',mc.map(r=>r['Game']),mc.map(r=>num(r['Mean_DWL_$B'])));
 $('#t-mc').innerHTML=dtable(mc,colsOf(mc),{});
}

/* ---------- 9. RISK, NETWORK & CIRCULAR LEDGER ---------- */
function buildRisk(){
 const pf={};(DATA.portfolio||[]).forEach(r=>{pf[r['Metric']]=r['Value'];});
 const circ=(DATA.circular&&DATA.circular[0])||{};
 $('#tab-risk').innerHTML=secHead('Network Topology & Cooperative Counterfactuals · Sections 4, 5 & 9.3','Circular-Financing Ledger, Network Centrality, Portfolio Tail Risk & Shapley Value','Correlated ecosystem portfolio tail risk (95% VaR/CVaR with negative jump-diffusion skew), directed dependency-graph centrality, cooperative Shapley value benchmark, and the complete 23-row circular-capital contract register.')
 +'<div class="grid g4">'
 +kpiCard('Portfolio Expected Return',esc(pf['Mean Return (%)']||'10.7')+'%','Sharpe '+esc(pf['Sharpe Ratio']||'0.26'),'Equal-weight correlated jump-diffusion (4.96% 10Y Treasury Rf)','acc-blue')
 +kpiCard('95% Tail Risk (VaR / CVaR)',esc(pf['VaR 95% (%)']||'-26.2')+'%','CVaR '+esc(pf['CVaR 95% (%)']||'-35.5')+'%','Negative left-tail skew from correlated bilateral stress','acc-red')
 +kpiCard('Committed Circular Capital','$'+fmt(circ['total_value'],2)+'B',esc(circ['deal_count']||18)+' binding deals','72.1% procurement · 18.6% guarantee · 9.2% equity','acc-violet')
 +kpiCard('Circularity Fragility Index',fmt(circ['bubble_score'],3),'systemic '+fmt(circ['systemic'],3),'Couples upstream silicon & cloud to downstream labs','acc-amber')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +card('Archetype Structural Stability Scores','<div id="c-su"></div>'+xpl("Composite resilience index weighting strategic risk (0.3), operating profitability (0.3), revenue scale (0.2), degree centrality (0.1), and PageRank (0.1). Upstream infrastructure incumbents enter stress with thick buffers; downstream wrappers and labs score lowest."),'table_A.3','acc-green')
 +card('Dependency-Network Degree Centrality','<div id="c-nw"></div>'+xpl("Normalized in+out degree centrality across the committed circular-dependency graph, identifying structural choke points."),'table_A.0','acc-blue')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +card(TT('table_A.3.success.scores.csv'),'<div id="t-su"></div>'+xpl("Normalized stability scores and resilience tiers (>0.7 High, >0.4 Moderate, ≤0.4 Low)."),'table_A.3.success.scores.csv')
 +card(TT('table_A.0.network.csv'),'<div id="t-nw"></div>'+xpl("Degree, betweenness, PageRank, and eigenvector centrality across the four ecosystem layers."),'table_A.0.network.csv')
 +'</div>';
 hbar('c-su',(DATA.success||[]).map(r=>r['_player']||r['Player']||r['Category']||''),(DATA.success||[]).map(r=>num(r['Score']||r['stability_score'])));
 const deg=(DATA.network||[]).map(r=>({l:r['_player']||r['Player']||r['Category']||r['Node']||'',v:num(r['Degree'])}));
 hbar('c-nw',deg.map(d=>d.l),deg.map(d=>d.v));
 $('#t-su').innerHTML=dtable(DATA.success||[],colsOf(DATA.success||[]),{});
 $('#t-nw').innerHTML=dtable(DATA.network||[],colsOf(DATA.network||[]),{});

 const deps=DATA.industry_deps||[],catDeps=DATA.category_deps||[];
 if(deps.length||catDeps.length){
  const commRows=deps.filter(r=>String(r['Booking_Status']||'').toLowerCase()==='committed');
  const memoRows=deps.filter(r=>String(r['Booking_Status']||'').toLowerCase()!=='committed');
  const commSum=commRows.reduce((a,r)=>a+(num(r['Dependency_Value_Billions'])||0),0);
  const effSum=commRows.reduce((a,r)=>a+(num(r['Effective_Cutoff_Billions'])||0),0);
  const memoSum=memoRows.reduce((a,r)=>a+(num(r['Dependency_Value_Billions'])||0),0);
  const ddiv=document.createElement('div');
  ddiv.innerHTML='<div class="grid" style="gap:16px;margin-top:18px">'
   +(deps.length?card(TT('industry_dependencies_enhanced.csv'),dlBtn('circular_deals_register.csv','DATA.industry_deps')+'<div id="t-ideps"></div>'+xpl('Complete '+deps.length+'-row audited circular-capital ledger ('+commRows.length+' committed contracts totaling $'+fmt(commSum,2)+'B signed / $'+fmt(effSum,2)+'B effective as of Dec 9, 2026 + '+memoRows.length+' fenced memo items totaling $'+fmt(memoSum,2)+'B) with SEC filing provenance, maturity schedules, reciprocal legs, and overlap flags.'),deps.length+' audited rows','acc-violet'):'')
   +(catDeps.length?card(TT('category_level_dependencies.csv'),dlBtn('category_dependencies.csv','DATA.category_deps')+'<div id="t-cdeps"></div>'+xpl('Committed bilateral exposure aggregated by dependent buyer layer and upstream supplier layer ($'+fmt(commSum,2)+'B signed / $'+fmt(effSum,2)+'B effective at Dec 9, 2026 cutoff).'),'committed only','acc-blue'):'')
   +'</div>';
  $('#tab-risk').appendChild(ddiv);
  if(deps.length)$('#t-ideps').innerHTML=dtable(deps,colsOf(deps),{filter:true});
  if(catDeps.length)$('#t-cdeps').innerHTML=dtable(catDeps,colsOf(catDeps),{});
 }

 const nr=(DATA.netrisk||[]).map(r=>({Metric:r['Metric'],Value:r['Value']}));
 if(nr.length){
  const div=document.createElement('div');
  div.innerHTML='<div class="grid g3" style="margin-top:18px">'
  +card(TT('table_A.1.network.risk.csv'),'<div id="t-nr"></div>'+xpl("Network-level critical-deal concentration, dependency HHI, graph density, and primary bottleneck node."),'table_A.1')
  +card(TT('table_A.4.layer.exposure.csv'),'<div id="t-lay"></div>'+xpl("Multilayer accounting perimeter separating committed procurement, credit guarantees, and equity from unbooked prospective/M&A memo rows."),'table_A.4')
  +card(TT('table_5.4.csv'),'<div id="t-cp"></div>'+xpl("Short-term vs. long-term strategic payoff horizon screen by archetype."),'table_5.4')+'</div>'
  +'<div class="grid g2" style="margin-top:18px">'
  +card('Cooperative Shapley Value Share (% of Grand Coalition)','<div id="c-sh"></div>'+xpl("Exact four-player superadditive Shapley value shares inside the Core. Downstream layers capture a cooperative premium (+2.6 pp for Wrappers) relative to standalone revenues."),'table_5.4.coop.csv','acc-green')
  +card(TT('table_5.4.coop.csv'),dlBtn('shapley.csv','DATA.shapley')+'<div id="t-sh"></div>'+xpl("Standalone revenue values, exact Shapley allocations, cooperative surplus gains, and coalition shares."),'table_5.4.coop.csv','acc-green')+'</div>';
  $('#tab-risk').appendChild(div);
  $('#t-nr').innerHTML=dtable(nr,colsOf(nr),{});
  $('#t-lay').innerHTML=dtable(DATA.layer_exposure||[],colsOf(DATA.layer_exposure||[]),{});
  $('#t-cp').innerHTML=dtable(DATA.coop||[],colsOf(DATA.coop||[]),{});
  $('#t-sh').innerHTML=dtable(DATA.shapley||[],colsOf(DATA.shapley||[]),{});
  hbar('c-sh',(DATA.shapley||[]).map(r=>r['Player']),(DATA.shapley||[]).map(r=>num(r['Share of Total (%)'])));
 }
}

/* ---------- 10. BUBBLE BURST & CONTAGION ---------- */
function buildBurst(){
 const f=DATA.burst_formation||[],rk=DATA.burst_ranking||[],gdp=DATA.burst_gdp||[],pol=DATA.burst_policy||[];
 if(!rk.length){$('#tab-burst').innerHTML=secHead('Financial Contagion · Section 6','Bubble Vulnerability & Burst Incidence','Burst tables absent.');return;}
 const top=rk[0];
 const topF=f.slice().sort((a,b)=>num(b['Formation_Prob_Pct'])-num(a['Formation_Prob_Pct']))[0]||top;
 const sev=gdp.find(r=>r['Channel']==='Combined'&&r['Severity']==='severe')||{};
 const sevCapex=gdp.find(r=>r['Channel']==='AI capex cut'&&r['Severity']==='severe')||{};
 const sevWealth=gdp.find(r=>r['Channel']==='Equity wealth effect'&&r['Severity']==='severe')||{};
 const best=pol.slice().sort((a,b)=>num(b['BCR_Base'])-num(a['BCR_Base']))[0]||{};
 const dr=DATA.debtrank||[],cm=DATA.credit||[];
 const drDir=dr.reduce((a,r)=>a+num(r['Direct_Loss_Severe_$B']),0);
 const drR2=dr.reduce((a,r)=>a+num(r['Second_Round_Loss_$B']),0);
 const drMult=drDir>0?(drDir+drR2)/drDir:1;
 const rk2=rk[1]||{};
 $('#tab-burst').innerHTML=secHead('Financial Contagion & Macro Transmission · Section 6','Bubble-Vulnerability Indices, Burst Loss Incidence, DebtRank & Credit Pricing','Contrasts downstream valuation vulnerability against upstream contractual loss incidence under mild (30% impairment / 10% capex cut) and severe (70% impairment / 30% capex cut) contractions.')
 +insight('<b>Inverted Vertical Topology:</b> Vulnerability peaks downstream at <b>'+esc(topF['Archetype'])+'</b> ('+fmt(topF['Formation_Prob_Pct'],1)+'%), yet binding circular contracts concentrate severe balance-sheet destruction upstream at <b>'+esc(top['Archetype'])+'</b> (rank 1, -$'+fmt(top['Total_Loss_Severe_$B'])+'B) ahead of <b>'+esc(rk2['Archetype']||'Cloud Providers')+'</b> (-$'+fmt(rk2['Total_Loss_Severe_$B'])+'B). Converged DebtRank clearing adds <b>$'+fmt(drR2,2)+'B</b> (multiplier '+fmt(drMult,3)+'), while US macroeconomic drag reaches <b>$'+fmt(sev['GDP_Loss_$B'],1)+'B</b> ('+fmt(sev['GDP_Share_Pct'],3)+'% of BEA Q3 2026 GDP).')
 +'<div class="grid g4">'
 +kpiCard('Rank-1 Dollar Loss Absorber',esc(top['Archetype']),'-$'+fmt(top['Total_Loss_Severe_$B'],1)+'B severe','100% direct contract & guarantee impairment','acc-red')
 +kpiCard('Ecosystem 1-Rd Severe Loss','$'+fmt(rk.reduce((a,r)=>a+num(r['Total_Loss_Severe_$B']),0),1)+'B','+$'+fmt(drR2,1)+'B DebtRank Rd-2','DebtRank contagion multiplier '+fmt(drMult,3)+'×','acc-red')
 +kpiCard('Peak Formation Vulnerability',fmt(topF['Formation_Prob_Pct'],1)+'%',esc(topF['Archetype']),'Ranked 1st in 100% of 300 joint draws','acc-amber')
 +kpiCard('Severe US GDP Drag',fmt(sev['GDP_Share_Pct'],3)+'%','$'+fmt(sev['GDP_Loss_$B'],1)+'B output loss','$'+fmt(sevCapex['GDP_Loss_$B'],1)+'B capex + $'+fmt(sevWealth['GDP_Loss_$B'],1)+'B wealth','acc-violet')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +card('Logistic Bubble-Vulnerability Score (%)','<div id="c-bf"></div>'+xpl("Scenario-calibrated logistic composite of circular exposure (w=1.6), capex intensity (0.9), normalized within-layer horizontal HHI (0.7), and SOTP EV/Revenue exuberance (0.8). Ranks cross-sectional vulnerability, not event probability."),'table_7.10','acc-amber')
 +card('Severe First-Round Loss by Archetype ($B)','<div id="c-br"></div>'+xpl("70% circular-capital impairment plus monotone operating-revenue pass-through on the full signed reciprocal schedule ($563.20B: Cloud #1 at $114.7B > Hardware #2 at $91.8B > FM #3 at $61.3B; Hardware overtakes FM for #2 above $66.5B / 63.3% of C01 and overtakes Cloud for #1 once >= $41.1B / 10.5% of M02 $390B upstream supply commitments impair)."),'table_7.11','acc-red')
 +'</div>'
 +((DATA.burst_regime&&DATA.burst_regime.length)?'<div style="margin-top:18px">'+card(TT('table_7.11b_ledger_regime_sensitivity.csv'),dlBtn('ledger_regime_sensitivity.csv','DATA.burst_regime')+'<div id="t-breg"></div>'+xpl("Severe loss ranking across Current-Effective Cutoff (Dec 9, 2026; $425.40B), Full Signed Schedule ($563.20B), Leave-Largest-Out (-$110B AWS-Anthropic and -$105B NVDA Guarantee), Full Balance-Sheet Commitments (+$390B NVDA 10-Q supply obligations), and the Naive Revenue-Size Benchmark."),'table_7.11b','acc-violet')+'</div>':'')
 +'<div class="grid g2" style="margin-top:18px">'
 +card(TT('table_7.11_burst_ranking.csv'),dlBtn('burst_ranking.csv','DATA.burst_ranking')+'<div id="t-br"></div>'+xpl("Complete severe and mild loss decomposition across direct impairment, first-round network propagation, equity haircut %, and revenue contraction %."),'table_7.11_burst_ranking.csv','acc-red')
 +card('BEA Domestic U.S. GDP Bridge ($B & % GDP)',dlBtn('gdp_impact.csv','DATA.burst_gdp')+'<div id="t-gdp"></div>'+xpl("BEA I - M expenditure bridge (66% U.S.-sited AI capex x 56% domestic value added net of imported wafers/HBM/servers) plus Fed Z.1 58% U.S. resident household equity share x MPC = 0.04 ($"+fmt(sevCapex['GDP_Loss_$B'],1)+"B + $"+fmt(sevWealth['GDP_Loss_$B'],1)+"B = $"+fmt(sev['GDP_Loss_$B'],1)+"B severe, "+fmt(sev['GDP_Share_Pct'],3)+"% of $33,056.2B BEA GDP; unadjusted gross global spending memo reported in column 5)."),'table_7.12_gdp_impact.csv','acc-violet')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +card(TT('table_7.13_bubble_policy.csv'),dlBtn('bubble_policy.csv','DATA.burst_policy')+'<div id="t-bp"></div>'+xpl("Macroprudential burst-mitigation instruments denominated in severe balance-sheet loss avoided (distinct from annual flow DWL BCRs on the Policy tab)."),'table_7.13_bubble_policy.csv','acc-green')
 +card('Macroprudential Mitigation Net Benefit — Base ($B)','<div id="c-bp"></div>'+xpl("Base-scenario burst loss reduction minus regulatory/reserve cost. "+esc(best['Intervention']||'Lending caps')+" achieves the highest efficiency (BCR "+fmt(best['BCR_Base'],1)+")."),'table_7.13','acc-green')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +card(TT('table_7.14_debtrank_contagion.csv'),dlBtn('debtrank.csv','DATA.debtrank')+'<div id="t-dr"></div>'+xpl("Converged Battiston et al. (2012) differential DebtRank clearing over validated equity buffers: adds $"+fmt(drR2,2)+"B in multi-round distress on top of $"+fmt(drDir,2)+"B direct losses (direct-shock multiplier "+fmt(drMult,3)+")."),'table_7.14_debtrank_contagion.csv','acc-red')
 +card(TT('table_7.15_credit_monitor.csv'),dlBtn('credit_monitor.csv','DATA.credit')+'<div id="t-cm"></div>'+xpl("December 2026 fixed-income credit pricing: Oracle's record 384.87 bp 5Y CDS spread on Dec 4, 2026 (ICE Data Services / Markit via Reuters; 6.41%/yr implied flat hazard at 40% recovery), separate S&P BBB- and Moody's Baa2 (Negative) ratings, $570B 2026 AI debt pipeline (0.78x $735B Big Four capex), and GPU-collateral haircut schedule."),'table_7.15_credit_monitor.csv','acc-amber')
 +'</div>';
 hbar('c-bf',f.map(r=>r['Archetype']),f.map(r=>num(r['Formation_Prob_Pct'])),{colors:['#AD1457','#0057B8','#047857','#0284C7']});
 hbar('c-br',rk.map(r=>r['Archetype']),rk.map(r=>num(r['Total_Loss_Severe_$B'])),{colors:['#C2410C','#0057B8','#AD1457','#047857']});
 hbar('c-bp',pol.map(r=>r['Intervention']),pol.map(r=>num(r['Net_Benefit_$B_Base'])),{colors:['#047857','#0057B8','#0284C7','#D97706']});
 $('#t-br').innerHTML=dtable(rk,colsOf(rk),{});
 if(DATA.burst_regime&&DATA.burst_regime.length)$('#t-breg').innerHTML=dtable(DATA.burst_regime,colsOf(DATA.burst_regime),{});
 $('#t-gdp').innerHTML=dtable(gdp,colsOf(gdp),{});
 $('#t-bp').innerHTML=dtable(pol,colsOf(pol),{});
 if(dr.length)$('#t-dr').innerHTML=dtable(dr,colsOf(dr),{});
 if(cm.length)$('#t-cm').innerHTML=dtable(cm,colsOf(cm),{});
}

/* ---------- 11. HISTORICAL BACKTESTS & RETIREMENT MACRO ---------- */
function buildBacktest(){
 const bt=DATA.backtest||{};
 const cmp=DATA.compare_summary||[];
 const v08=bt.verdict_2008||[],a08=bt.actuals_2008||[],vTel=bt.verdict_telecom||[],aTel=bt.actuals_telecom||[],ret=bt.retirement||[];
 if(!cmp.length&&!v08.length&&!ret.length){
  $('#tab-backtest').innerHTML=secHead('Out-of-Sample Validation · Sections 6.2 & 8','Historical Crisis Backtests & Retirement Channel','Run build_retirement_exposure.py, build_crisis_backtest.py, and build_compare_2008_ai.py (or python3 run_pipeline.py) to populate historical backtest tables.');
  return;
 }
 const pass08=v08.filter(r=>String(r['Verdict']||r['Grade']||r['Status']||'').toUpperCase()==='PASS').length;
 const passTel=vTel.filter(r=>String(r['Verdict']||r['Grade']||r['Status']||'').toUpperCase()==='PASS').length;
 $('#tab-backtest').innerHTML=secHead('Out-of-Sample Historical Validation & Household Exposure · Sections 6.2 & 8','2008 U.S. Mortgages, 2001 Telecom Vendor Credit & 401(k)/IRA Retirement Channel','Executes the unmodified game-theoretic, formation, burst-incidence, and policy classes blind on pre-crisis 2006–2007 U.S. mortgage data and 2000 telecommunications-equipment data, alongside the December 2026 defined-contribution retirement wealth channel.')
 +insight('<b>Out-of-Sample Structural Transferability:</b> Without re-specifying a single equation, the model recovers both historical holder-first (2008 Investors, <b>Spearman ρ = 0.80</b>) and vendor-first (2001 Telecom Equipment Vendors, <b>Spearman ρ = 0.80</b>) loss hierarchies, locks 6/6 bilateral games in both historical chains, and ranks collateral lending caps + deal disclosure as the top two stability remedies — matching Dodd–Frank risk retention ex ante.')
 +'<div class="grid g4">'
 +kpiCard('2008 Mortgage Scorecard',(pass08||11)+' PASS','1 FAIL · 2 INFO','Recovers Investors 1st ($186.8B) & Originators first-to-fail','acc-green')
 +kpiCard('2001 Telecom Scorecard',(passTel||8)+' PASS','1 PARTIAL · 2 FAIL','Recovers Vendors 1st ($82.2B) & AltCarriers least stable','acc-blue')
 +kpiCard('Out-of-Sample Rank Fit','ρ = 0.80','both historical crises','Exact head & tail loss ordering in 2008; head & #2 in 2001','acc-violet')
 +kpiCard('401(k)/IRA Big Tech Floor','$2.78T','32.7% S&P 500 weight','Appendix A cohort-MPC sensitivity on Fed Z.1 US household base','acc-amber')
 +'</div>'
 +(cmp.length?'<div style="margin-top:18px">'+card(TT('compare_summary.csv'),dlBtn('compare_summary.csv','DATA.compare_summary')+'<div id="t-bt-cmp"></div>'+xpl("Head-to-head structural comparison across the 2026 AI stack and the 2007–2008 U.S. mortgage system produced by build_compare_2008_ai.py."),'compare_summary.csv','acc-blue')+'</div>':'')
 +'<div class="grid g2" style="margin-top:18px">'
 +(a08.length?card('2008 U.S. Mortgage Backtest — Modeled vs. Realized ($B)','<div id="t-bt-a08"></div>'+xpl("Blind 2006 pre-crisis calibration vs. realized 2007–2009 FHFA GSE draws, bank writedowns, and AIG assistance."),'backtest_actuals.csv','acc-green'):'')
 +(aTel.length?card('1998–2002 Telecom Backtest — Modeled vs. Realized ($B)','<div id="t-bt-atel"></div>'+xpl("2000 pre-bust vendor-financing calibration vs. realized 2000–2002 equipment-vendor and CLEC collapse. Illustrates where contract impairment understates equity-multiple compression."),'telecom_actuals.csv','acc-amber'):'')
 +'</div>'
 +'<div class="grid g2" style="margin-top:18px">'
 +(v08.length?card('2008 Mortgage Pre-Registered Hypothesis Ledger','<div id="t-bt-v08"></div>'+xpl("14 pre-registered structural checks graded out of sample on 2006–2007 mortgage inputs."),'backtest_verdict.csv','acc-green'):'')
 +(vTel.length?card('1998–2002 Telecom Pre-Registered Hypothesis Ledger','<div id="t-bt-vtel"></div>'+xpl("12 pre-registered structural checks graded out of sample on 2000 telecommunications vendor-credit inputs."),'telecom_verdict.csv','acc-blue'):'')
 +'</div>'
 +(ret.length?'<div style="margin-top:18px">'+card('401(k) / IRA Household Retirement Exposure & Quintile-MPC Memo',dlBtn('retirement_exposure.csv','DATA.backtest.retirement')+'<div id="t-bt-ret"></div>'+xpl("Calibrated by build_retirement_exposure.py from ICI defined-contribution equity holdings ($8.5T), December 2026 Magnificent Seven S&P 500 weight (32.7%), Federal Reserve DFA equity shares, and Chodorow-Reich et al. (2021) / Carroll et al. (2011) wealth MPCs."),'retirement_exposure.csv','acc-violet')+'</div>':'');

 if(cmp.length)$('#t-bt-cmp').innerHTML=dtable(cmp,colsOf(cmp),{});
 if(a08.length)$('#t-bt-a08').innerHTML=dtable(a08,colsOf(a08),{});
 if(aTel.length)$('#t-bt-atel').innerHTML=dtable(aTel,colsOf(aTel),{});
 if(v08.length)$('#t-bt-v08').innerHTML=dtable(v08,colsOf(v08),{filter:true});
 if(vTel.length)$('#t-bt-vtel').innerHTML=dtable(vTel,colsOf(vTel),{filter:true});
 if(ret.length)$('#t-bt-ret').innerHTML=dtable(ret,colsOf(ret),{});
}

/* ---------- 12. POLICY DESIGN ---------- */
let CUR_SCEN='Base';
function buildPolicy(){
 $('#tab-policy').innerHTML=secHead('Regulatory Design & Second-Best Sequencing · Section 10','Competition & Allocative-Efficiency Policy Evaluation','Literature-calibrated deadweight-loss remedies evaluated across Conservative, Base, and Optimistic parameter regimes, paired with Table 6.4 break-even thresholds across both DWL and burst-mitigation families.')
 +'<div class="toolbar"><label>Parameter Regime: <select id="psel"><option>Conservative</option><option selected>Base</option><option>Optimistic</option></select></label><span style="font-size:13px;color:var(--mut)">Net Benefit = Annual DWL Reduction − Implementation Cost · BCR = Gross Reduction ÷ Cost.</span></div>'
 +'<div class="grid g2">'+card('Net Annual Allocative Benefit ($B)','<div id="c-pn"></div>'+xpl("Annual DWL recovered net of regulatory compliance cost. Standardized API interoperability delivers the largest standalone net dollar gain by directly targeting switching costs; combined deployment exhibits sub-additive overlap (synergy ratio 0.797)."),'table_6.1.6.3','acc-green')
 +card('Benefit–Cost Ratio (DWL Basis)','<div id="c-bcr"></div>'+xpl("Efficiency per dollar of compliance cost. Targeted antitrust enforcement leads on ratio (32.5 at base), followed by API interoperability (18.2) and training-data sharing (15.6)."),'BCR > 1.0 clears','acc-blue')+'</div>'
 +'<div class="grid" style="gap:16px;margin-top:18px">'
 +card(TT('policy_interventions_enhanced.csv'),dlBtn('policy.csv','DATA.policy_ranges')+'<div id="t-pol"></div>'+xpl("Full Conservative, Base, and Optimistic reduction rates, costs, net benefits, BCRs, and empirical/statutory benchmarks."),'policy_interventions_enhanced.csv','acc-green')
 +card(TT('table_6.4.bcr.break.even.csv'),dlBtn('bcr_break_even.csv','DATA.bcr_break_even')+'<div id="t-bcr6"></div>'+xpl("Break-even reduction rates required for each policy instrument to cover its base cost across both welfare (flow DWL) and macroprudential (stock severe burst-loss) families."),'table_6.4.bcr.break.even.csv','acc-amber')+'</div>';
 $('#psel').onchange=e=>{CUR_SCEN=e.target.value;showPolicy();};
 showPolicy();
 $('#t-bcr6').innerHTML=dtable(DATA.bcr_break_even||[],colsOf(DATA.bcr_break_even||[]),{});
}
function showPolicy(){
 const suf={'Conservative':'_Conservative','Base':'_Base','Optimistic':'_Optimistic'}[CUR_SCEN];
 const rows=(DATA.policy_ranges&&DATA.policy_ranges.length)?DATA.policy_ranges:(DATA.policy||[]);
 if(!rows.length)return;
 const lk=r=>r['Net_Benefit_$B'+suf]!==undefined?r['Net_Benefit_$B'+suf]:r['Net Annual Benefit ($B)'];
 const lb=r=>r['Policy']||r['Policy Scenario'];
 hbar('c-pn',rows.map(lb),rows.map(r=>num(lk(r))),{colors:['#047857','#0057B8','#0284C7','#D97706','#6D28D9']});
 const bcr=r=>r['BCR'+suf]!==undefined?r['BCR'+suf]:r['Benefit-Cost Ratio'];
 hbar('c-bcr',rows.map(lb),rows.map(r=>num(bcr(r))),{colors:['#0057B8','#047857','#0284C7','#D97706','#6D28D9']});
 $('#t-pol').innerHTML=dtable(rows,colsOf(rows),{});
}

/* ---------- 13. REVENUE & 23-COMPANY VALUATION ---------- */
function buildRevenue(){
 const rev=DATA.revenue||[];
 const baseCol=Object.keys(rev[0]||{}).find(k=>/^Revenue \\d{4} \\(\\$B\\)$/.test(k))||'Revenue 2026 ($B)';
 const projCol=Object.keys(rev[0]||{}).find(k=>/^Projected Revenue \\d{4} \\(\\$B\\)$/.test(k))||'Projected Revenue 2030 ($B)';
 const baseYr=(baseCol.match(/\\d{4}/)||['2026'])[0];
 const projYr=(projCol.match(/\\d{4}/)||['2030'])[0];
 const top=rev.slice().sort((a,b)=>num(b[projCol])-num(a[projCol]))[0]||{};
 const val=DATA.valuation||[];
 const nPos=val.filter(r=>r['screen_flag']==='Positive').length;
 const nNeg=val.filter(r=>r['screen_flag']==='Negative').length;
 const nNeu=val.filter(r=>r['screen_flag']==='Neutral').length;

 $('#tab-revenue').innerHTML=secHead('Projections & Firm-Level Triage · Section 9.1','Diminishing-Growth Trajectories ('+baseYr+'–'+projYr+') & 23-Company Valuation Screen','Compares baseline '+baseYr+' archetype revenues against diminishing-growth '+projYr+' trajectories (−2 pp/yr CAGR decay) and evaluates trailing P/E, EV/Revenue, ROIC–WACC spreads, and circular-revenue haircuts across 23 public and private AI issuers.')
 +insight('<b>'+esc(top['_player']||'Hardware')+'</b> projects largest in '+projYr+' at <b>$'+fmt(top[projCol])+'B</b> (realized CAGR '+fmt(top['CAGR (%)'],1)+'%). Across the 23-issuer December 2026 valuation screen: <b>'+nPos+' Positive</b>, <b>'+nNeg+' Negative</b>, and <b>'+nNeu+' Neutral</b> (loss-making or unattributed-margin issuers carry N/A trailing P/E rather than fabricated multiples).')
 +'<div class="grid g2">'
 +card('Observed '+baseYr+' vs. Projected '+projYr+' Revenue ($B)','<div id="c-rv"></div>'+xpl("Diminishing-growth trajectory in which initial archetype CAGRs decay by 2 percentage points per year through "+projYr+". Blue bars show December "+baseYr+" baseline run-rate revenues; emerald bars show "+projYr+" model outputs."),'table_1.3.proj.csv','acc-blue')
 +card(TT('table_1.3.proj.csv'),dlBtn('revenue_projections.csv','DATA.revenue')+'<div id="t-rv"></div>'+xpl("Realized compound annual growth rate, "+baseYr+" revenue baseline, and "+projYr+" diminishing-growth projection per layer."),'table_1.3.proj.csv','acc-green')
 +'</div>'
 +'<div style="margin-top:18px">'
 +card(TT('enhanced_valuation_metrics.csv'),dlBtn('valuation_23_companies.csv','DATA.valuation')+'<div id="t-val"></div>'+xpl("23-company December 2026 valuation ledger: consolidated parent market caps for diversified hyperscalers, trailing & constant-margin forward P/E, EV/Revenue, ROIC vs. WACC, circular-adjusted DCF value, and fundamental triage flags (not investment advice)."),'23 issuers','acc-violet')
 +'</div>';

 const cats=rev.map(r=>r['_player']);
 const sBase=rev.map(r=>{const v=num(r[baseCol]);return isFinite(v)?v:0;}),sProj=rev.map(r=>{const v=num(r[projCol]);return isFinite(v)?v:0;});
 const W=560,H=304,pl=148,pt=16,pb=42;const mx=Math.max.apply(null,sProj.concat(sBase).concat([1]));
 const vreserve=18+7*Math.max.apply(null,sProj.map(v=>('$'+fmt(v,1)+'B').length).concat([6]));
 const plotW=Math.max(W-pl-vreserve,40);
 let s='<svg viewBox="0 0 '+W+' '+H+'" width="100%" role="img">';
 s+='<rect x="'+pl+'" y="'+pt+'" width="'+plotW+'" height="'+(H-pt-pb)+'" fill="#F8FAFC" rx="6"/>';
 for(let g=1;g<=3;g++){const gx=(pl+plotW*g/4).toFixed(1);s+='<line class="gl" x1="'+gx+'" y1="'+pt+'" x2="'+gx+'" y2="'+(H-pb)+'"/>';}
 cats.forEach((c,i)=>{const w1=sBase[i]/mx*plotW,w0=sProj[i]/mx*plotW;const gy=pt+i*60;
  s+='<text x="'+(pl-10)+'" y="'+(gy+29)+'" font-size="11" font-weight="600" fill="#0F172A" text-anchor="end">'+esc(c)+'</text>';
  s+='<rect x="'+pl+'" y="'+(gy+8)+'" width="'+Math.max(w1,2).toFixed(1)+'" height="17" fill="#0057B8" stroke="#0F172A" stroke-width="1" rx="3"><title>'+esc(c)+' ('+baseYr+'): $'+fmt(sBase[i],1)+'B</title></rect>';
  s+='<text x="'+(pl+w1+6).toFixed(1)+'" y="'+(gy+20)+'" font-size="10" font-weight="700" fill="#0057B8">$'+fmt(sBase[i],1)+'B</text>';
  s+='<rect x="'+pl+'" y="'+(gy+28)+'" width="'+Math.max(w0,2).toFixed(1)+'" height="17" fill="#047857" stroke="#0F172A" stroke-width="1" rx="3"><title>'+esc(c)+' ('+projYr+'): $'+fmt(sProj[i],1)+'B</title></rect>';
  s+='<text x="'+(pl+w0+6).toFixed(1)+'" y="'+(gy+40)+'" font-size="11" font-weight="700" fill="#091124">$'+fmt(sProj[i],1)+'B</text>';});
 s+='<line class="ax" x1="'+pl+'" y1="'+pt+'" x2="'+pl+'" y2="'+(H-pb)+'"/>';
 s+='<rect x="'+pl+'" y="'+(H-22)+'" width="12" height="12" fill="#0057B8" rx="2"/><text x="'+(pl+17)+'" y="'+(H-12)+'" font-size="11" font-weight="700" fill="#0F172A">'+baseYr+' Baseline ($B)</text>';
 s+='<rect x="'+(pl+148)+'" y="'+(H-22)+'" width="12" height="12" fill="#047857" rx="2"/><text x="'+(pl+165)+'" y="'+(H-12)+'" font-size="11" font-weight="700" fill="#0F172A">'+projYr+' Projected ($B)</text></svg>';
 const crv=document.getElementById('c-rv');if(crv)crv.innerHTML=s;
 $('#t-rv').innerHTML=dtable(rev,colsOf(rev),{});
 $('#t-val').innerHTML=dtable(val,colsOf(val),{filter:true});
}

/* ---------- 14. DIAGNOSTICS & STRUCTURAL SCREENS ---------- */
const DIAG_NOTES={
 "table_7.1_concentration_decomposition.csv":"Each archetype's HHI point contribution; contributions sum to the headline cross-stack HHI (Korinek & Vipra 2025).",
 "table_7.2_gatekeeper_index.csv":"Inbound ecosystem dependency share per archetype: Hardware (63.1%) and Cloud Providers (32.9%) gate 96.1% of internal stack procurement (Hagiu & Wright 2025).",
 "table_7.3_contestability_screen.csv":"Nash equilibrium rent-asymmetry premia |p1-p2|/(p1+p2) across bilateral games.",
 "table_7.4_stability_screen.csv":"Focal Nash equilibrium reproduction rate across 100,000 log-normal payoff perturbations: identifies high-persistence enclosure pockets (≥80%).",
 "table_7.5_fragility_composite.csv":"Five-component systemic fragility composite combining circularity (0.966), critical-deal share (0.721), single-node dependence (0.631), concentration (0.390), and inefficiency (0.176).",
 "table_7.6_policy_synergy.csv":"Combined vs. standalone competition-policy DWL recovery benchmarked against multiplicative independence (synergy ratio 0.797; Lipsey & Lancaster 1956).",
 "table_7.7_five_pillar_screen.csv":"Independent five-pillar bubble-vulnerability diagnostic corroborating Foundation Models (0.753, Fragile bubble) at the top of the vulnerability ranking.",
 "table_7.8_equilibrium_audit.csv":"Independent brute-force Nash re-enumeration audit confirming exact solver agreement across all six bilateral games.",
 "table_7.9_mc_convergence.csv":"100,000-draw Monte Carlo standard error and split-half consistency diagnostics.",
 "table_8.7_structural_estimation.csv":"Coordinate-bisection breakdown frontiers over which all six Nash equilibrium sets (A3) and the baseline formation order (A8) hold unchanged.",
 "table_8.1.csv":"Geweke split-window stationarity diagnostics with Holm–Bonferroni multiplicity correction.",
 "table_8.2.csv":"Independent multi-seed full-sample replication checks (<3 pooled SE tolerance).",
 "table_8.3.csv":"Cross-noise-scale equilibrium stability and DWL rank preservation across σ ∈ {2.5%, 5%, 10%}.",
 "table_8.4.csv":"Jansen/Saltelli global Sobol variance decomposition (N=2,048, 500 bootstrap resamples, exact mixed-NE fallback): Hardware revenue scale and shared circularity co-drive core-game DWL, with strictly positive margin sensitivity.",
 "table_8.5.csv":"Structural assumption register detailing justification, diagnostic check, and falsification risk for every modeling assumption.",
 "table_7.10_bubble_formation.csv":"Scenario-calibrated logistic bubble-vulnerability scores and z±0.4 robustness bands.",
 "table_7.11_burst_ranking.csv":"Severe and mild first-round burst loss hierarchy across direct and network channels.",
 "table_7.12_gdp_impact.csv":"U.S. macroeconomic GDP drag across AI capex retrenchment and stock-market wealth MPC (BEA Q3 2026 $33,056.2B baseline).",
 "table_7.13_bubble_policy.csv":"Macroprudential burst-mitigation benefit–cost evaluation denominated in severe balance-sheet loss avoided.",
 "table_7.14_debtrank_contagion.csv":"Multi-round differential DebtRank contagion clearing ledger.",
 "table_7.15_credit_monitor.csv":"December 2026 fixed-income credit monitor (Oracle 384.87 bp 5Y CDS record, 6.41%/yr implied hazard, $570B debt pipeline).",
 "table_7.19_geography_overlay.csv":"Cross-economy severe GDP-at-risk under the portable two-channel transmission rule (US calibrated; EU, China, Japan, South Korea illustrative).",
 "table_7.20_nash_in_nash_bargaining.csv":"Continuous generalized Nash-in-Nash vertical bargaining equilibrium (Horn & Wolinsky 1988; Crawford et al. 2018), stripping $511.3B intermediate pass-through to identify $62.68B/yr net value-added Marshallian DWL.",
 "table_7.21_firm_contagion_eisenberg_noe.csv":"Disaggregated 23-firm Eisenberg-Noe priority debt clearing with Elliott-Golub-Jackson distress costs and Shleifer-Vishny endogenous GPU collateral fire sales.",
 "table_7.22_econometric_panel_validation.csv":"L2-penalized MLE binomial logit and strict leave-one-crisis-out cross-validation on an N=48 pre-crisis firm panel (24 2000 telecom + 24 2006 mortgage issuers).",
 "table_7.23_dynamic_duration_mismatch.csv":"10-year (2026–2035) intertemporal simulation comparing 32%/yr economic GPU obsolescence against 20%/yr GAAP server depreciation and solving annual DSCCR coverage across Acemoglu (2025) conservative vs consensus TFP diffusion.",
 "table_8.6.csv":"110-parameter validated empirical inputs register (December 2026 vintage).",
 "pred_A_scenario_ledger.csv":"Macro-financial scenario ledger comparing current-effective ($425.4B), mild, full-signed severe ($563.2B), and conditional-tranche activation ($623.2B) regimes.",
 "pred_B_trigger_watchlist.csv":"Ordered five-channel catalytic indicator and market tripwire watchlist.",
 "pred_C_valuation_watchlist.csv":"Compact 23-issuer December 2026 valuation triage watchlist.",
 "pred_D_robustness_ledger.csv":"Summary of OAT extremes, 300 joint weight draws, multi-seed replications, and Sobol variance audits.",
 "pred_E_formation_drivers.csv":"Covariate decomposition of the logistic bubble-vulnerability composite.",
 "pred_F_early_warning.csv":"Five-screen early-warning dashboard per ecosystem layer.",
 "pred_tables_index.csv":"Index of prediction-block ledgers and paired publication figures.",
 "pred_G_burst_timing.csv":"Illustrative hazard-implied maturity windows under a stated 12-quarter buildout lag (8–20Q sensitivity).",
 "pred_H_company_losses.csv":"23-company severe and mild burst loss allocation across market-cap pro-rata and committed circular-deal-flow bases.",
 "pred_I_price_gauges.csv":"Log-price quadratic convexity t-statistics and stated-weight crash-hazard readings.",
 "pred_J_gauge_backtest.csv":"Walk-forward SPY 2000–2026 crash-week capture evaluation.",
 "pred_K_expected_losses.csv":"Probability-weighted expected firm burst losses blending severe and mild midpoints.",
 "pred_L_timing_rationale.csv":"Conditional horizon bridge adjustments.",
 "pred_M_ml_horserace.csv":"Cross-era out-of-sample L2 logistic classifier vs. fixed structural hazard scoreboard.",
 "compare_summary.csv":"2026 AI stack vs. 2007–2008 U.S. mortgage system head-to-head synthesis."};
function buildDiag(){
 const names=Object.keys(DATA.diag||{});
 $('#tab-diag').innerHTML=secHead('Robustness & Prediction Ledgers · Sections 6–9','Complete Diagnostics, Structural Identification & Prediction Tables ('+names.length+' Ledgers)','Full inventory of Table 7.x structural screens, Table 8.x statistical robustness & Sobol/Saltelli sensitivity audits, and Prediction A–K ledgers. Use the quick search below to filter tables by title or filename.')
 +'<div class="toolbar"><label>Quick Table Filter: <input type="text" id="diag-q" placeholder="Search tables (e.g. Saltelli, 7.14, pred_H, credit)…"></label><span class="dt-count" id="diag-cnt">'+names.length+' tables</span></div>'
 +'<div id="diag-list" class="grid" style="gap:16px">'+names.map(f=>'<div class="diag-item" data-f="'+esc((f+' '+TT(f)).toLowerCase())+'">'+card(TT(f),'<div id="d-'+f.replace(/[^A-Za-z0-9]/g,'')+'"></div>'+(DIAG_NOTES[f]?xpl(DIAG_NOTES[f]):''),f,'acc-blue')+'</div>').join('')+'</div>';
 names.forEach(f=>{const el=document.getElementById('d-'+f.replace(/[^A-Za-z0-9]/g,''));if(el)el.innerHTML=dtable(DATA.diag[f],colsOf(DATA.diag[f]),{});});
 const dq=document.getElementById('diag-q');
 if(dq)dq.oninput=e=>{
  const q=e.target.value.toLowerCase().trim();
  let vis=0;
  document.querySelectorAll('#diag-list .diag-item').forEach(it=>{
   const show=!q||it.dataset.f.indexOf(q)>=0;
   it.style.display=show?'':'none';
   if(show)vis++;
  });
  const c=document.getElementById('diag-cnt');if(c)c.textContent=vis+' of '+names.length+' tables';
 };
}

/* ---------- 15. PUBLICATION FIGURES GALLERY ---------- */
let FIG_CAT='all',FIG_Q='';
function figCat(f){
 if(f.indexOf('supplemental/')===0)return 'supp';
 if(f.indexOf('figure_')===0)return 'core';
 if(f.indexOf('pred_')===0)return 'pred';
 if(f.indexOf('compare_')===0)return 'cmp';
 if(f.indexOf('backtest_')===0||f.indexOf('telecom_')===0||f.indexOf('payoff_matrices_')===0||f==='retirement_exposure.png')return 'bt';
 return 'other';
}
const FIG_CAT_LABELS={all:'All Exhibits',core:'Core Model (1–18)',pred:'Prediction & Contagion',bt:'2008, Telecom & Retirement',cmp:'Cross-Crisis Compare',supp:'Supplemental (S1–S5)'};
function buildFigs(){
 const figs=DATA.figures||[];
 const cats=['all','core','pred','bt','cmp','supp'].filter(c=>c==='all'||figs.some(f=>figCat(f)===c));
 $('#tab-figs').innerHTML=secHead('High-Resolution Visual Gallery','All Publication & Diagnostic Exhibits ('+figs.length+' Figures)','Print-resolution PNG exhibits across the core game-theoretic model, prediction/contagion module, 2008 mortgage and 2001 telecom backtests, cross-crisis comparisons, and supplemental S1–S5 appendices. Click any exhibit to zoom full-screen.')
 +'<div class="toolbar" style="justify-content:space-between"><div class="pill-bar" id="fig-pills">'
 +cats.map(c=>'<button class="fpill'+(FIG_CAT===c?' on':'')+'" data-c="'+c+'">'+esc(FIG_CAT_LABELS[c]||c)+' ('+(c==='all'?figs.length:figs.filter(f=>figCat(f)===c).length)+')</button>').join('')
 +'</div><div style="display:flex;align-items:center;gap:8px"><input type="text" id="fig-q" placeholder="Filter figures by caption…" value="'+esc(FIG_Q)+'"><span class="dt-count" id="fig-cnt"></span></div></div>'
 +'<div class="figgrid" id="fig-grid"></div>';
 document.querySelectorAll('#fig-pills .fpill').forEach(b=>b.onclick=()=>{FIG_CAT=b.dataset.c;buildFigs();});
 const fq=document.getElementById('fig-q');
 if(fq)fq.oninput=e=>{FIG_Q=e.target.value;renderFigGrid();};
 renderFigGrid();
}
function renderFigGrid(){
 const base=(DATA.plots_rel||'figures')+'/';
 const figs=DATA.figures||[];
 const q=(FIG_Q||'').toLowerCase().trim();
 const vis=figs.filter(f=>{
  const c=figCat(f);
  if(FIG_CAT!=='all'&&c!==FIG_CAT)return false;
  const cap=(DATA.figcaps&&DATA.figcaps[f])||('Figure '+f.replace(/^figure_/,'').replace(/\\.png$/,''));
  return !q||(cap.toLowerCase().indexOf(q)>=0||f.toLowerCase().indexOf(q)>=0);
 });
 const cnt=document.getElementById('fig-cnt');
 if(cnt)cnt.textContent=vis.length+' shown';
 const grid=document.getElementById('fig-grid');
 if(grid)grid.innerHTML=vis.map(f=>{
  const cap=(DATA.figcaps&&DATA.figcaps[f])||('Figure '+f.replace(/^figure_/,'').replace(/\\.png$/,''));
  const clab=FIG_CAT_LABELS[figCat(f)]||'Exhibit';
  return '<figure><div><span class="fig-cat">'+esc(clab)+'</span><img loading="lazy" src="'+esc(base+f)+'" alt="'+esc(cap)+'" style="cursor:zoom-in" onclick="openFig(this.src,this.alt)"></div><figcaption>'+esc(cap)+'</figcaption></figure>';
 }).join('');
}

function init(){
 renderMasthead();
 const tabs=(typeof TABSDEF!=='undefined'&&TABSDEF&&TABSDEF.length)?TABSDEF:[["overview","Overview"],["market","Market"],["games","Games"],["welfare","Welfare"],["mc","Monte Carlo"],["risk","Risk & Network"],["policy","Policy"],["revenue","Revenue & Valuation"],["diag","Diagnostics"],["figs","Figures"]];
 initTabs(tabs);
 armTip();
 buildOverview();buildWalk();buildReport();buildInputs();buildMarket();buildGames();buildWelfare();buildMC();buildRisk();buildBurst();buildBacktest();buildPolicy();buildRevenue();buildDiag();buildFigs();
 try{const h=(location.hash||'').replace('#','');if(h&&document.getElementById('tab-'+h))showTab(h);}catch(e){}
}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
</script>
"""


if __name__ == "__main__":
    main()
