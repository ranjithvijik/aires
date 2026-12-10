# AI Ecosystem Game Theory — Computational Pipeline

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-372%2F372-brightgreen)](#tests-and-coverage)
[![Coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)](#tests-and-coverage)

*Licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

Models the AI industry as a four-archetype game (Hardware, Cloud Providers,
Foundation Models, LLM Wrappers) bound by 17 committed circular-financing edges ($856.60B; 19 rows tracked
including a $500B prospective facility and a $12.93B vertical-integration
acquisition that are disclosed, not booked), solves the six pairwise games, and carries the solution
through welfare accounting, bubble diagnostics, burst-incidence ranking,
GDP-at-risk, a 23-company valuation screen, and priced policy interventions.
A prediction addendum computes an illustrative hazard-implied burst window
(first-tip system median Q2'29 under a stated 12-quarter lag; calendar timing
remains unassigned in the prediction registry), splits burst losses across all
23 screened companies on market-cap and committed deal-flow bases (NVIDIA
midpoint $117.1B), and optionally triangulates both with price-based convexity
and crash-hazard gauges when `tables/price_history_weekly.csv` is supplied.
Every number in the paper ([`article/ai_circularity_article.pdf`](article/ai_circularity_article.pdf)),
the technical report, and the dashboard is produced by this pipeline.

## Table of contents

- [Quickstart](#quickstart)
- [Pipeline stages](#pipeline-stages)
- [Data flow](#data-flow)
- [Repository layout](#repository-layout)
- [Module map](#module-map-ai_ecosystem_modelpy)
- [Outputs inventory](#outputs-inventory)
- [Reproducibility](#reproducibility)
- [Open-weights scenario](#open-weights-scenario-chinese-model-channel)
- [Tests and coverage](#tests-and-coverage)
- [CLI reference](#cli-reference)
- [Scope and limits](#scope-and-limits)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Citing this work](#citing-this-work)
- [Contributing](#contributing)

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install numpy pandas matplotlib seaborn networkx scipy scikit-learn openpyxl python-docx Pillow beautifulsoup4
python3 run_pipeline.py                 # full 10-stage chain (see below, ~60-70 min)
python3 run_pipeline.py --verify-only   # fast (<1 s) audit of all 10 stages' deliverables
```

> ⚠️ **Prerequisite Note on LaTeX Source (`article/`):**  
> `article/ai_circularity_article.tex` is the **handwritten source manuscript** and an essential input to the pipeline. Its prose is handwritten, but its Table 8.7 values are **not**: the `ai_ecosystem_model` stage renders them from live output into `article/generated_a8_intervals.tex`, which the manuscript `\input`'s (never retype those intervals by hand). Ensure `article/ai_circularity_article.tex` is present in the `article/` directory before running `run_pipeline.py` or `python3 -m unittest test_ai_ecosystem_model` (the test suite audits its prose and structure for live consistency, and the `pdf` stage compiles it into `article/ai_circularity_article.pdf`). Auxiliary typesetting files (`.aux`, `.toc`, `.out`, `.log`) are created automatically by `pdflatex`.

Consolidated package need per file (direct + transitive imports, verified
against each file's import statements):

| File | Must be installed | Notes |
|------|-------------------|-------|
| `ai_ecosystem_model.py` | numpy, pandas, matplotlib, seaborn, networkx, scipy | openpyxl optional (`.xlsx` skipped without it, CSV/LaTeX still land); IPython optional, import-guarded |
| `build_technical_report.py` | all model deps above, plus python-docx, Pillow | imports `ai_ecosystem_model`, so the model deps ride along |
| `build_interactive_dashboard.py` | all model deps above, plus python-docx | reads `tables/*.csv`, `tables/backtest/*.csv`, `figures/` (+ `supplemental/`), `run_pipeline.py`, and the technical DOCX; the emitted 15-tab `dashboard.html` runs fully offline with zero external dependencies |
| `test_ai_ecosystem_model.py` | everything above, plus scikit-learn, openpyxl | imports the model plus all stage modules; audits `article/ai_circularity_article.tex`; `coverage` needed only for the coverage-report command |
| `build_prediction_enhancement.py` | numpy, pandas, matplotlib, scikit-learn | regenerates `pred_*` exhibits from `tables/` (no model import; price-gauge/ML-horserace exhibits run when `tables/price_history_weekly.csv` is present) |
| `build_retirement_exposure.py` | numpy, pandas, matplotlib | reads `tables/table_7.12_gdp_impact.csv` + sourced constants; writes `tables/backtest/retirement_exposure.*` + figure |
| `build_crisis_backtest.py` | all model deps above | imports `ai_ecosystem_model`, so the model deps ride along |
| `build_compare_2008_ai.py` | numpy, pandas, matplotlib | reads backtest/model tables, writes `compare_summary` + exhibits |
| `build_prediction_artifacts.py` | python-docx, beautifulsoup4, **pandoc ≥ 3** (binary) | converts `article/ai_circularity_article.tex` to DOCX/HTML; stdlib otherwise |
| `run_pipeline.py` | stdlib only | shells out to the stage scripts, so a full run needs the union of the rows above |

The PDF stage needs a LaTeX distribution providing `pdflatex`.
Requires **Python 3.9+**; the orchestrator (`run_pipeline.py`) itself uses
only the standard library, so it never blocks on a missing dependency before
telling you which stage needs what.

> **Price history note (optional input):** `tables/price_history_weekly.csv`
> (NVDA/QQQ/SPY weekly closes, 1998 → Dec 2026, split/dividend-adjusted) is an
> optional vendored input for the convexity, crash-hazard, conditional-call,
> and ML horse-race exhibits (`pred_I`, `pred_J`, `pred_L`, `pred_M` and their
> three figures). When absent, `build_prediction_enhancement.py`, `run_pipeline.py`,
> and `article/ai_circularity_article.tex` gracefully warn and skip those
> price-only exhibits while building every contract- and model-based deliverable.
> Fetch it once with `yfinance` if you want to populate or refresh the price
> vintage; no stage downloads market data at build time.

> **Tip:** if you only want the numeric results (tables/figures) without the
> DOCX report, dashboard, tests, or PDF, call `python3 ai_ecosystem_model.py`
> directly. `run_pipeline.py --skip-pdf` still runs every other stage and
> only skips typesetting.

## Pipeline stages

`run_pipeline.py` drives ten stages in topological order, failing fast with
the missing artifact named. Every upstream exhibit producer (model, report,
retirement exposure, prediction exhibits, backtests, comparisons, and
dashboard) runs **before** the test suite and `pdflatex` so that tests verify
fresh artifacts and no PDF is built from stale or unverified outputs.

```mermaid
flowchart TD
    A["1. Model — python3 ai_ecosystem_model.py (~1 min)\nSolves games, writes 47 table triples to tables/\nand 18 figures (+5 supplemental) to figures/"]
    A --> G1{"Gate: every expected table + figure present?"}
    G1 -->|yes| B["2. Report — python3 build_technical_report.py (~10 min)\nRecomputes headlines from model classes, runs D1-D7 + G1-G5 integrity\nand placement audits, assembles AI_Ecosystem_Game_Theory_Technical_Report.docx"]
    B --> G2{"Gate: DOCX opens, mirrors resolve, audits pass?"}
    G2 -->|yes| C["3. Retirement — python3 build_retirement_exposure.py (~30 s)\n401(k)/IRA exposure floor + heterogeneous-MPC memo"]
    C --> D["4. Prediction exhibits — python3 build_prediction_enhancement.py (~2 min)\npred_* exhibits: timing, company losses, optional price gauges"]
    D --> E["5. Backtest — python3 build_crisis_backtest.py (~1 min)\n2008 + telecom tables (30) + 14 backtest figures via real model classes"]
    E --> F["6. Compare — python3 build_compare_2008_ai.py (~1 min)\ncompare_summary.csv + 3 head-to-head exhibits"]
    F --> G["7. Dashboard — python3 build_interactive_dashboard.py (~30 s)\nRenders 15-tab offline dashboard.html over tables/, tables/backtest/, 63 figures & report"]
    G --> G3{"Gate: dashboard.html written, DATA payload mirrors resolve?"}
    G3 -->|yes| H["8. Tests — python3 -m unittest test_ai_ecosystem_model (~45-50 min)\nFull 372-test unit + integration + gate suite incl. A8 battery & TeX audits"]
    H --> G4{"Gate: all tests green?"}
    G4 -->|yes| I["9. Article — pdflatex x2-3 in article/ (~1 min)\nai_circularity_article.pdf, auto 3rd pass if labels shift, log gated"]
    I --> J["10. Artifacts — python3 build_prediction_artifacts.py (~1 min)\nAI_Bubble_Burst_Prediction_Report.docx + prediction.html via pandoc"]
    G4 -.->|any red: stops here| STOP["No PDF. Fix the source, never weaken a test.\nOverride only with --skip-tests (logged as warning)."]
    R["Fast audit: --verify-only (verifies all 10 stages' deliverables in <1 s)\nResume mid-chain: --from ai_ecosystem_model|...|build_prediction_artifacts\nSkip typesetting: --skip-pdf · Skip prediction block: --skip-prediction"]
```

| # | Stage | Command | Observed duration | Verified artifact |
|---|-------|---------|-------------------|-------------------|
| 1 | Model | `python3 ai_ecosystem_model.py` | ~1 min | `tables/` (47 CSV/TeX/XLSX triples + `tables_index.csv`), `figures/` (18 PNG+PDF + 5 supplemental pairs), `article/generated_a8_intervals.tex` |
| 2 | Report | `python3 build_technical_report.py` | ~10 min | `AI_Ecosystem_Game_Theory_Technical_Report.docx` — narrative + tables; D1–D7 and G1–G5 integrity/placement audits must pass |
| 3 | Retirement exposure | `python3 build_retirement_exposure.py` | ~30 s | `tables/backtest/retirement_exposure.csv` + `figures/retirement_exposure.png`: sourced 401(k)/IRA exposure floor ($2.78T Big Tech slice) and heterogeneous-MPC wealth-channel memo ($4.7–5.5B vs $14.9B uniform) read live from Table 7.12 |
| 4 | Prediction exhibits | `python3 build_prediction_enhancement.py` | ~2 min | `pred_*` exhibits regenerated from model tables (label de-collision asserted): burst-timing window, 23-company committed-only losses, expected losses, plus optional convexity/hazard gauges and ML horse-race when `price_history_weekly.csv` is present |
| 5 | Backtest | `python3 build_crisis_backtest.py` | ~1 min | `tables/backtest/` (30 backtest tables incl. both verdict ledgers) + 14 figures via the real model classes: 8 `backtest_*` (2008, incl. Saltelli) + `payoff_matrices_2008` + `payoff_matrices_telecom` + 4 `telecom_*` (1998–2002 vintage, incl. Saltelli) |
| 6 | Compare | `python3 build_compare_2008_ai.py` | ~1 min | `tables/compare_summary.csv` + 3 head-to-head exhibits (rank shape, remedies, tail risk) |
| 7 | Dashboard | `python3 build_interactive_dashboard.py` | ~30 s | `dashboard.html` — 15-tab single-file offline research explorer (executive KPIs, 10-stage pipeline & 35-class tour, sticky-TOC report reader, 110-row inputs register, cross/within-layer HHI, live 2×2 games + Tables 3.5–3.7 audits, 19-deal circular ledger, burst/DebtRank/credit, 2008 & telecom backtests + retirement macro, policy scenarios, 23-firm valuation, diagnostics, and 63 categorized figures incl. S1–S5) |
| 8 | Tests | `python3 -m unittest test_ai_ecosystem_model -v` | ~45–50 min | Full 372-test automated suite (gates, mirrors, live-vs-prose battery, `article/` TeX/PDF audits, pipeline wiring, and live stage-main runs) |
| 9 | Article | `pdflatex` × 2–3 in `article/` | ~1 min | `ai_circularity_article.pdf` (auto 3rd pass when float labels shift; TeX log must show no errors / no undefined references) |
| 10 | Prediction artifacts | `python3 build_prediction_artifacts.py` | ~1 min | `AI_Bubble_Burst_Prediction_Report.docx` (report styles, H2 sections, literal APA citations) + `prediction.html` (standalone, embedded figures, MathJax, clickable TOC) from `article/ai_circularity_article.tex` via pandoc |

Audit, resume, and skip options:

```bash
python3 run_pipeline.py --verify-only   # fast (<1 s) audit of all 10 stages' outputs
python3 run_pipeline.py --from build_technical_report  # resume mid-chain
python3 run_pipeline.py --skip-tests    # build PDF even if red (not recommended)
python3 run_pipeline.py --skip-pdf      # skip the article PDF (prediction stages still run)
python3 run_pipeline.py --skip-prediction  # stop after the PDF
```

Every run writes a `run_pipeline_run_YYYYMMDD_HHMMSS.log` session file next to
the code, mirroring all stage output; each stage tool writes its own
per-run log too (`ai_ecosystem_model_run_*`, `build_technical_report_run_*`,
`build_interactive_dashboard_run_*`, `test_ai_ecosystem_model_run_*`).
Stale `__pycache__` directories are cleared automatically before Python
stages so rapid edits can never shadow new source with old bytecode.

## Data flow

```mermaid
flowchart TD
    subgraph inputs ["Inputs (embedded, December 2026 vintage)"]
        ED["EmbeddedDataSource\nrevenues, margins, valuations,\n19-row deal frame (17 committed)"]
        EDGAR["MarketDataSource\nlive SEC EDGAR lookup\nw/ offline fallback"]
        VAL["110-row validated register\n(Table 8.6, D1--D6 gates)"]
        PX["price_history_weekly.csv\nvendored NVDA/QQQ/SPY closes\n1998 to Dec 2026 (gauges)"]
        TEX["article/ai_circularity_article.tex\n(Handwritten manuscript)"]
    end
    subgraph model ["ai_ecosystem_model.py (35 classes)"]
        MS["Market structure\nHHI, Lerner, projections"]
        GT["Solved games\n6x 2x2 Nash/Pareto"]
        WE["Welfare + robustness\nDWL split, Monte Carlo,\nSaltelli, R1--R5"]
        BB["Bubble + policy\nformation, burst, GDP,\nBCRs, open-weights scenario"]
        VA["Valuation screen\n23 companies"]
    end
    ED --> MS & GT & WE & BB & VA
    EDGAR --> MS
    VAL --> MS
    MS & GT & WE & BB & VA --> T["tables/ + figures/ (+ supplemental/)"]
    T --> RPT["DOCX report"]
    T & TEX --> ART["article PDF\n(via pdflatex)"]
    PX --> PRED["prediction & backtest block (stages 3-6, 10)\nretirement, burst timing, company losses,\nbacktest/, compare_summary, prediction DOCX/HTML"]
    T & ART --> PRED
    T & RPT & PRED --> DASH["15-tab dashboard.html\n(unifies all tables, backtests, games, report & 63 figures)"]
```

## Repository layout

| Path | What it is |
|------|------------|
| `ai_ecosystem_model.py` | The analysis engine (35 classes, ~11.5k lines). Data → games → welfare → bubble → valuation → tables/figures |
| `build_technical_report.py` | Publication-grade DOCX generator: static analysis + lightweight re-analysis + artifact inventory. Detailed supplement to the article |
| `build_interactive_dashboard.py` | Single-file 15-tab HTML research explorer unifying core tables, backtests/retirement, live 2×2 games, technical report reader, and all 63 figures |
| `test_ai_ecosystem_model.py` | 372-test battery (unit + integration + gates + TeX source audits + pipeline wiring + live stage-main runs) |
| `run_pipeline.py` | Ten-stage topological orchestrator connecting every Python script, test suite, LaTeX PDF compile, and pandoc conversion (`--verify-only`, `--from`, `--skip-*`) |
| `build_prediction_enhancement.py` | Regenerates the 25 `pred_*` article exhibits from model tables (asserts label de-collision): burst timing, company losses, price gauges + backtests |
| `build_retirement_exposure.py` | 401(k)/IRA exposure table + figure from Table 7.12 (pipeline stage 3) |
| `build_crisis_backtest.py` | 2008 + telecom backtests via the real model classes → `tables/backtest/` + 14 figures (stage 5) |
| `build_compare_2008_ai.py` | 2008-vs-AI head-to-head → `tables/compare_summary.*` + 3 exhibits (stage 6) |
| `build_prediction_artifacts.py` | Converts the article TeX to `AI_Bubble_Burst_Prediction_Report.docx` + `prediction.html` (requires pandoc ≥ 3; stage 10) |
| `tables/` | 47 result triples (CSV/TeX/XLSX) + `tables_index.csv` + working CSVs + optional `price_history_weekly.csv` (for price gauges) |
| `figures/` | 18 pipeline figures (PNG + PDF) + `supplemental/` (S1–S5 pairs) + captions + `pred_*` / `backtest_*` / `telecom_*` / `compare_*` exhibits |
| `article/` | `ai_circularity_article.tex` (handwritten input source) + `generated_a8_intervals.tex` + built PDF (43-entry natbib bibliography, log gated clean) |

## Module map (`ai_ecosystem_model.py`)

```mermaid
flowchart TD
    D["Data + validation\nEmbeddedDataSource, MarketDataSource,\nDataValidator, DependencyEnhancer"] --> M["Market structure\nMarketStructureAnalyzer, ElasticitySensitivityAnalyzer,\nRevenueProjection"]
    M --> G["Strategic games\nGameTheoryFramework, CoordinationFailureAnalyzer,\nCooperativeGame"]
    G --> W["Welfare + robustness\nWelfareEconomicsAnalyzer, MonteCarloSimulator,\nSensitivityAnalysis, RobustnessBattery"]
    W --> B["Bubble + policy\nCircularDealsAnalyzer, BubbleBurstAnalyzer,\nSuccessProbabilityModel, PolicyInterventionAnalyzer,\nPortfolioRiskAnalysis"]
    B --> V["Valuation\nEnhancedValuationAnalyzer,\nValuationMetricsCalculator"]
    V --> O["Diagnostics + output\nLiteratureDiagnostics, VisualizationEngine,\nTableGenerator"]
    O --> T["47 tables + 18 figures (+5 supplemental)"]
```

Two design rules hold throughout: **figures never plot raw inputs** (every
chart renders solved-model outputs), and **uncertainty is reported as bands
and ranks, not points** (formation bands, 300-draw joint checks, no GDP
multipliers).

## Outputs inventory

- **Tables** — 47 triples (`table_*.csv/.tex/.xlsx`) plus `tables_index.csv`.
  Headliners: 1.1 market structure, 1.3 projections, 3.x games + 3.5–3.7
  audit block, 4.1 Monte Carlo, 5.4/Shapley, 6.x DWL interventions, 7.10–7.13
  bubble/burst/GDP/policy, 7.14 DebtRank, 7.15 credit monitor, 7.16–7.18
  evolution/markups/Shapley, 8.4–8.7 robustness battery + registers.
- **Figures** — 18 publication PNGs (+ vector PDFs): market, games, welfare,
  Monte Carlo, policy, projections, network, valuation and more; S1–S5
  supplemental diagnostics with companion tables.
- **Report** — the DOCX assembles narrative + every embedded table/figure with
  a placement gate: a misfiled exhibit fails the build instead of shipping
  silently.
- **Dashboard** — offline 15-tab `dashboard.html` with editorial serif/sans/tabular-numeral typography, masthead links to all PDF/HTML/DOCX deliverables, horizontal-split SVG charts, aligned 2×2 normal-form game matrices + Tables 3.5–3.7 audits, 19-deal circular ledger, 10-stage `run_pipeline.py` flow + 35-class guided tour, sticky-TOC report reader, `Backtests & Macro` tab (2008 mortgage crisis, 2001 telecom crisis, and 401(k)/IRA retirement exposure), semantic status badges, and a searchable/categorized 63-figure gallery (including `supplemental/s1`–`s5`).
- **Prediction block** — 25 `pred_*` figures (burst-timing window,
  23-company losses, convexity/hazard gauges + backtests, quant-memo
  expected-loss ranking + timing-call bridge, ML horse-race scoreboard),
  the 2008 backtest
  (`tables/backtest/`, incl. both verdict ledgers), the 2008-vs-AI comparison
  (`tables/compare_summary.*`), and the standalone deliverables
  `AI_Bubble_Burst_Prediction_Report.docx` + `prediction.html`, converted
  from the article TeX (stage 10 needs pandoc ≥ 3; otherwise `--skip-prediction`).
  DOCX is the editable Word deliverable; HTML is the standalone
  browser-readable version (figures embedded, no Word needed) — same content,
  different consumers. Design sets are disjoint by intent: the technical
  report embeds the 18 model figures + 5 supplemental, and its placement
  gate excludes the 43 prediction-block figures (they belong to the
  prediction deliverables, verified separately by stage 7's `PRED_FIGURES`
  gate plus the backtest/compare checks).

## Reproducibility

- Re-running `python3 ai_ecosystem_model.py` reproduces tables and figures
  exactly (global seed 42; joint-check seed 7).
- Two independent Nash enumerations must agree definitionally or the test
  gate fails the build.
- Ranks are the finding; levels are scenario-conditional markers.
- Key headline outputs: $259.87B aggregate DWL at 82.41% efficiency;
  formation 82.9 / 74.3 / 55.0 / 52.8%; severe burst $155.0B Hardware,
  $112.0B Cloud, $98.6B Foundation Models, $7.6B Wrappers ($373.1B total);
  GDP cost $235.4B (0.712%); burst-mitigation BCRs up to 44.8 and
  DWL-prevention BCRs up to 32.5.
- Prediction addendum: illustrative first-tip hazard median Q2'29 (10.0
  quarters, comonotonic bound under stated 12-quarter lag); NVIDIA severe
  midpoint $117.1B (expected $99.9B), Anthropic $49.7B ($44.9B), OpenAI
  $37.3B ($33.7B). Optional price-based convexity and hazard gauges run
  automatically whenever `tables/price_history_weekly.csv` is supplied.

## Open-weights scenario (Chinese-model channel)

Chinese labs contribute no edge to the frame (unverifiable terms), but the
downside channel is modeled, not just declared:

- `BubbleBurstAnalyzer.OPEN_WEIGHT_MARGIN` + `LOGIT['w_open']` feed
  `formation_probability(open_weights=True)` — free frontier weights compress
  FM API pricing, steepening formation odds where round-tripping is densest
  (FM 82.9% → 89.3% on current data, rank order preserved).
- `open_weights_shock()` + `open_weights_debtrank()` run the unmodified
  DebtRank engine under an FM-led margin shock.
- Registered as `S-LOGIT-w_open`, `S-OWM-*`, `X-CHN` (register now 110 rows).
- The published base path is numerically frozen: default calls are
  bit-identical with the flag off, so all tables, ranks, and paper numbers
  are unaffected.

## Tests and coverage

```bash
python3 -m unittest test_ai_ecosystem_model -v          # 372 tests, ~45-50 min
pip install coverage                                  # once, for the next line only
coverage run -m unittest test_ai_ecosystem_model -v && coverage report -m
# latest: 90% total — model 87%, dashboard 98%, report 94%, pipeline 99%,
# enhancement 99%, backtest 95%, compare 97%, retirement 95%, artifacts 99%.
# Every stage main runs live in TestPipelineIntegration (deterministic seeds),
# so bodies as well as wiring are measured; artifacts trails only on its
# missing-pandoc / missing-input fallback branches (see TestPipeline stubs).
python3 ai_ecosystem_model.py --selftest                 # 9-check embedded smoke gate
```

The suite gates every downstream artifact: `run_pipeline.py` will not
typeset the article PDF from a red suite unless `--skip-tests` is passed
explicitly, and doing so is logged as a warning in the run log.

```mermaid
flowchart TD
    subgraph unit ["Analyzer unit tests"]
        U1["Data and market\nEmbeddedData, MarketStructure,\nDependencyEnhancer, DataValidator,\nLiteratureDiagnostics"]
        U2["Games, welfare, robustness\nGameTheory + Proofs, Coordination,\nCooperativeGame, Welfare, MonteCarlo,\nSensitivity, RobustnessBattery"]
        U3["Bubble and risk\nCircularDeals, BubbleBurst,\nOpenWeights, DebtRankClearing,\nCreditMonitor, StructuralEstimation"]
        U4["Revenue and valuation\nRevenueProjection, PortfolioRisk,\nStabilityScores, Valuation,\nElasticity, Policy"]
    end
    subgraph proofs ["Proof and identity tests"]
        P1["GameTheoryProofs\nEconomicsIdentities\nStatisticsIdentities\nPayoffProportionality\nStaticRigor, Helpers"]
    end
    subgraph outputs ["Output and gate tests"]
        O1["Report, dashboard and tables\nRptHelpers, DocxPrimitives,\nDashboardHelpers, TableHelpers,\nPlacementOrder, InputsRegister,\nExtractors, PayloadLive,\nTolerantParsers, ReportEnhancements,\nA8ProseMatchesLiveBattery"]
        O2["End to end & TeX audits\nIntegration, GtMain, RptMain,\nDashMain, RunLogFiles, AuditTables,\nSupplementalOutputs, ReportE2E,\nManuscriptTitle, GeographyOverlay"]
    end
    subgraph pipe ["Pipeline tests"]
        PL["Pipeline wiring\nPipeline, PipelineIntegration"]
    end
    unit --> proofs
    proofs --> outputs
    outputs --> pipe
    pipe --> GATE["pdf stage gate\nall 372 green or no typeset"]
```

## CLI reference

```bash
python3 ai_ecosystem_model.py                            # solve + write tables/figures
python3 build_technical_report.py [--ai_ecosystem_model-dir D] [--out O.docx]
python3 build_interactive_dashboard.py [--tables-dir D] [--plots-dir P]
    [--ai_ecosystem_model-file G] [--report R.docx] [--out O.html]
python3 run_pipeline.py [--verify-only]
    [--from {ai_ecosystem_model,build_technical_report,build_retirement_exposure,build_prediction_enhancement,build_crisis_backtest,build_compare_2008_ai,dashboard,tests,pdf,build_prediction_artifacts}]
    [--skip-tests] [--skip-pdf] [--skip-prediction]
python3 build_retirement_exposure.py           # stage 3 only (needs Table 7.12 from stage 1)
python3 build_prediction_enhancement.py       # stage 4 only (needs tables/ from stage 1)
python3 build_crisis_backtest.py              # stage 5 only (needs stage 1 outputs)
python3 build_compare_2008_ai.py              # stage 6 only (needs stages 1 & 5 outputs)
python3 build_prediction_artifacts.py         # stage 10 only (needs article/ TeX + figures)
```

## Scope and limits

- US-scope model: Chinese labs contribute no edge (unverifiable terms);
  the open-weights downside channel runs as an explicit scenario (above).
- Static one-shot games (no dynamics, learning, or entry); burst scenario
  impairs contracted capital under fixed policy.
- Financial incidence only: the welfare frame prices misallocated capital,
  not distributional or existential outcomes.

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `pdflatex not found` | Install TeX Live/MacTeX, or `--skip-pdf` |
| `Missing inputs: article/ai_circularity_article.tex` | The source manuscript `ai_circularity_article.tex` must be present in `article/` before running tests or typesetting. It is a handwritten input file, not generated by code. Restore or check out `article/ai_circularity_article.tex`. |
| Stale outputs after editing | Re-run from the changed stage; `__pycache__` is auto-cleared |
| Tests fail after editing | Suite gates outputs — fix source, never weaken the test |
| `.xlsx` files missing | `pip install openpyxl` (CSV/LaTeX still land without it) |
| Missing TeX inputs | Run the `ai_ecosystem_model` stage first; resume with `--from` |
| Pipeline hangs on `pdflatex` | The stage runs `pdflatex -interaction=nonstopmode`, so a hang usually means it is waiting on stdin — check `article/ai_circularity_article.log` and look for an unclosed environment in the `.tex` |
| Stage 10 fails on `pandoc` | `build_prediction_artifacts.py` needs the pandoc binary (≥ 3): `brew install pandoc` / `apt install pandoc`, or stop after the PDF with `--skip-prediction` |
| Integration tests choke on `figures/` or `tables/` | Stray conflict duplicates (`figure_1 2.png`, `table_x 3.xlsx`, …) break the directory-globbing gates — move any `* N.*` files out of `figures/` and `tables/` and re-run |
| Suite stops at `tests`: `test_no_orphan_tables_in_dashboard_payload` lists CSVs | Every `tables/*.csv` must be reachable from the dashboard payload (diag keys, `R()` reads, or mirrors). If the test names files, the newly added producer isn't surfacing them yet — add diag/title coverage in `build_interactive_dashboard.py` (see the `pred_*` loop) instead of weakening the test |
| `ModuleNotFoundError` mid-stage | Re-run the `pip install` line above inside the active virtual environment; each stage's exact requirement subset is listed under [Quickstart](#quickstart) |

## FAQ

**Can I run just one stage without the full chain?**  
Yes — each stage script (`ai_ecosystem_model.py`, `build_technical_report.py`,
`build_interactive_dashboard.py`) can be invoked directly; `run_pipeline.py`
only adds ordering, artifact verification, and logging on top.

**Does the pipeline generate `article/ai_circularity_article.tex`?**  
No. `ai_circularity_article.tex` is the **handwritten source manuscript**. The model stage generates table-level TeX fragments (`tables/table_*.tex`) plus `article/generated_a8_intervals.tex` (Table 8.7 intervals, `\input` by the manuscript), but the root article file `article/ai_circularity_article.tex` must exist before running tests or typesetting. Auxiliary files (`.aux`, `.toc`, `.out`, `.log`, `.pdf`) are created automatically by `pdflatex`.

**Why does the test suite run before the PDF stage instead of after?**  
So that a broken model or report never gets typeset into a polished-looking
but unverified PDF — see [Pipeline stages](#pipeline-stages).

**Do I need pandoc?**  
Only for stage 10 (`build_prediction_artifacts.py`), which converts the article
TeX into the prediction DOCX/HTML. Without pandoc ≥ 3, run with
`--skip-prediction` and still get everything through the article PDF.

**Do I need a LaTeX installation to use the model or dashboard?**  
No — `pdflatex` is only required for the final article PDF stage; skip it
with `--skip-pdf` and still get tables, figures, the DOCX report, and the
dashboard.

## Citing this work

If you use this pipeline, its tables/figures, or the accompanying article in
academic or professional work, please cite the repository and the article
PDF (`article/ai_circularity_article.pdf`). Add your preferred citation
format here, for example:

```
Keerikkattil, Ranjith Viji. "Circular Capital in the Artificial Intelligence Stack:
A Game-Theoretic Analysis of Market Power, Financial Fragility, and Welfare."
University of Baltimore, Merrick School of Business. December 2026.
```

## Contributing

Issues and pull requests are welcome. Before submitting a change:

1. Run the full test suite (`python3 -m unittest test_ai_ecosystem_model -v`) and confirm it is green.
2. Never weaken or delete a failing test to make the suite pass — fix the underlying source instead.
3. Re-run `python3 run_pipeline.py` (or the relevant stage) to confirm downstream artifacts still verify.
4. Describe which stage(s) your change affects in the PR description.
