"""Authored qualitative inputs, proposition definitions, and literature review.

Architectural boundary:
  This module contains ONLY qualitative scholarly text, institutional scope
  assumptions, falsification criteria, and bibliographic citations that are not
  outputs of the computational engine. Every empirical aggregate, solved game
  equilibrium, welfare channel, contagion loss, sensitivity statistic, backtest
  result, valuation multiple, and policy benefit-cost ratio in
  article/ai_circularity_article.tex is computed and injected programmatically
  by build_manuscript_tex.py from live pipeline outputs.
"""

PAPER_METADATA = {
    "title_head": "Circular Capital in the Artificial Intelligence Stack",
    "title_sub": "A Game-Theoretic Analysis of Market Power, Financial Fragility, and Welfare",
    "author": "Ranjith Viji Keerikkattil",
    "affiliation": "Merrick School of Business, University of Baltimore",
    "repo_url": "https://github.com/ranjithvijik/aires",
    "keywords": (
        "artificial intelligence; circular financing; vendor credit; non-cooperative "
        "game theory; market concentration; financial contagion; competition policy."
    ),
    "jel_codes": "D43, E44, G01, G12, L13, L41, O33.",
    "disclosure": (
        "The author declares no external funding, consulting relationships, or "
        "competing financial interests related to any public or private issuer "
        "analyzed in this study."
    ),
}

# Qualitative calibrated probability language (IPCC-style structured forecasting).
LIKELIHOOD_SCALE_ROWS = [
    ("Very likely", "85--95\\%"),
    ("Likely", "65--80\\%"),
    ("More likely than not", "50--65\\%"),
    ("Toss-up", "$\\sim$50\\%"),
    ("Unlikely", "$<35\\%$"),
]

# Qualitative proposition definitions; quantitative scale markers in P3 and P6
# are formatted dynamically from live GDP and DebtRank outputs at build time.
PROPOSITION_TEMPLATES = [
    ("P1", "Material AI-asset repricing occurs before the current committed capex cycle matures",
     "Likely ($\\sim$65\\%)", "Medium", "Falsification Tests 1--2"),
    ("P2", "\\emph{Conditional on a severe contraction,} upstream infrastructure absorbs top dollar losses (Cloud \\#1 on circular schedules; {burst_order_tex} signed; HW \\#1 with M02 supply)",
     "Likely ($\\sim$80\\%)", "High", "Falsification Test 3 (downstream $>$ upstream)"),
    ("P3", "Severe BEA-bridged U.S.\\ domestic GDP drag lands near \\${gdp_band_lo}--{gdp_band_hi}B ($\\sim${gdp_pct_lo}--{gdp_pct_hi}\\% of GDP), led by domestic VA capex cuts",
     "More likely than not ($\\sim$55\\%)", "Medium", "Repricing without U.S.-sited AI capex contraction"),
    ("P4", "Frontier-lab financing stress acts as the most proximate catalytic trigger",
     "Likely ($\\sim$70\\%)", "Medium", "Initial break outside lab funding (Sec.~\\ref{sec:triggers})"),
    ("P5", "{top_form_arch} exhibit the highest cross-sectional vulnerability index",
     "More likely than not ($\\sim$60\\%)", "Medium", "Formation top-rank reversal across screens"),
    ("P6", "Second-round DebtRank equity-buffer contagion remains contained ($\\sim$\\${dr_r2_round}B), led by labs and Hardware",
     "More likely than not ($\\sim$60\\%)", "Medium", "Leveraged GPU collateral fire sale (Sec.~\\ref{sec:contagion})"),
    ("P7", "Optimal policy sequences mandatory circular-deal disclosure (1st) ahead of GPU-lending caps (2nd), antitrust (3rd), and API interoperability (4th)",
     "Likely ($\\sim$70\\%)", "Medium", "Common-horizon EPV rank reversal (Sec.~\\ref{sec:policy})"),
    ("P8", "Specific calendar date of repricing onset",
     "Unassigned (---)", "Low", "Excluded by structural design (illustrative clock in App.~\\ref{sec:appendix-extensions})"),
]

FALSIFICATION_CRITERIA_TEX = r"""\begin{itemize}[leftmargin=1.8em,itemsep=2pt,topsep=3pt]
  \item \textbf{Falsification Test 1 (Organic monetization):} Frontier foundation-model laboratories convert private and newly listed valuation marks into audited, positive-margin end-customer revenue at current capital scale without new round-trip vendor commitments (retires P1 and P5).
  \item \textbf{Falsification Test 2 (Unstressed tranche absorption):} Disclosed milestone-contingent funding tranches ($\sim$\${cond_tranches_b:.0f}~billion) and uncommenced FY2029 data-center lease guarantees draw down on schedule across a full hardware-depreciation cycle without credit-spread widening or rating downgrades among infrastructure issuers (retires P1).
  \item \textbf{Falsification Test 3 (Upstream-incidence reversal):} Re-estimated contractual exposures or an observed sectoral downturn generate larger absolute dollar balance-sheet impairments in downstream Foundation Models or LLM Wrappers than in upstream infrastructure (Cloud Providers across bilateral circular schedules, or Hardware once $\geq {c01_r2_pct:.1f}\%$ of its FY2029 guarantee activates for Rank~2 and $\geq {hw_thresh_pct:.1f}\%$ of its Form~10-Q upstream supply commitments activate for Rank~1, refuting P2).
\end{itemize}"""

LITERATURE_REVIEW_TEX = r"""\subsection{Five Strands of Prior Research}
Our analysis integrates five distinct literatures in financial economics, industrial organization, game theory, and macroeconomics.

\emph{Econometric bubble detection versus contractual balance-sheet mapping.} Time-series tests identify speculative episodes through explosive autoregressive price behavior, including the supremum augmented Dickey--Fuller (SADF) procedure of \citet{phillips2011} and its generalized multiple-bubble extension \citep{phillips2015}. Empirical analyses of the late-1990s technology boom demonstrate how genuine technological breakthroughs can coexist with equity valuations detached from realizable cash flows \citep{ofek2003}, while \citet{greenwood2019} show that sharp sector-wide price run-ups combined with heavy issuance substantially elevate crash risk. Price-based tests detect \emph{whether} asset valuations follow explosive trajectories, whereas bilateral contract mapping determines \emph{where balance-sheet losses crystallize} once demand decelerates; the two approaches are complementary.

\emph{General-purpose technologies and macro-financial leverage.} Building on the economic framework for AI prediction established by \citet{agrawal2018,agrawal2019}, micro-level studies document substantial task-level productivity gains from generative AI adoption \citep{noy2023,brynjolfsson2025}. At the aggregate level, however, general-purpose technologies exhibit prolonged complementary-investment lags --- the productivity J-curve \citep{david1990,brynjolfsson2021} --- creating a temporal gap between upfront infrastructure expenditure and downstream monetization. Macroprudential institutions increasingly highlight this mismatch: the International Monetary Fund identifies an AI valuation correction as a salient downside risk to global growth \citep{imf2026b} and warns that major technology firms are ``starting to leverage up'' with potential duration mismatches \citep{imf2026}, while the Bank for International Settlements flags circular AI supply-chain financing as an emerging financial-stability concern \citep{bis2026}.

\emph{Non-cooperative equilibrium selection, platform lock-in, and vertical foreclosure.} Bundling and proprietary ecosystems in cloud infrastructure follow classic information-goods pricing logic \citep{shapiro1999,bakos2000}, reinforced by customer switching costs and network externalities \citep{klemperer1987,farrell2007}, transaction-cost hold-up under physical and temporal asset specificity \citep{klein1978,williamson1985}, endogenous sunk costs \citep{sutton1991}, and semiconductor scale barriers \citep{scherer1990}. Where pairwise vertical games admit multiple pure Nash equilibria, we apply the payoff- and risk-dominance selection theory of \citet{harsanyi1988}, contrast static outcomes against the superadditive cooperative benchmark of \citet{shapley1953}, and evaluate infinite-horizon folk-theorem sustainability under both grim-trigger Nash reversion \citep{friedman1971} and player-specific optimal subgame-perfect punishments \citep{benoit1985}. Contemporary digital competition frameworks --- including the European Digital Markets Act \citep{eu2022}, the European Commission's digital-era competition report \citep{cremer2019}, vertical AI stack models \citep{hagiu2025}, modern antitrust enforcement theory \citep{baker2019}, and data-portability analysis \citep{kramer2020} --- motivate our candidate policy instruments, alongside the Federal Trade Commission's section 6(b) study documenting cloud equity investments paired with reciprocal compute commitments \citep{ftc2025}. Allocative deadweight loss is decomposed across monopoly pricing \citep{harberger1954}, quality degradation \citep{spence1975}, strategic coordination failure \citep{cooper1988}, and innovation foreclosure \citep{aghion2005}, while policy bundling is disciplined by the theory of second best \citep{lipsey1956}.

\emph{Vendor financing, illiquid collateral, and network contagion.} Procyclical vendor credit amplified equipment collapses during the 2001 telecommunications bust, while \citet{shleifer1992} demonstrate that specialized, homogeneous physical assets suffer severe fire-sale discounts when leveraged industry insiders face correlated distress. To model multi-round counterparty distress propagation across committed procurement and guarantee links without double-counting cyclic exposures, we adopt the network DebtRank framework of \citet{battiston2012} in its continuous differential formulation \citep{bardoscia2015}, and translate equity-value impairment into aggregate consumption drag via empirical stock-market wealth marginal propensities to consume \citep{carroll2011,chodorowreich2021}.

\emph{Scaling concentration, global sensitivity, and institutional calibration anchors.} Frontier AI model development exhibits steep economies of scale in compute, data, and capital that foster structural concentration even without predatory conduct \citep{korinek2025}. Parameter identification across our nonlinear game and contagion solvers is evaluated via variance-based global Sobol sensitivity decomposition \citep{saltelli2010}. Our empirical calibration draws exclusively on public institutional benchmarks: data-center electricity trajectories from the International Energy Agency \citep{iea2026}, enterprise AI spending growth from IDC \citep{idc2026}, long-horizon data-center capex projections from PwC \citep{pwc2026}, U.S.\ nominal GDP and fiscal baselines from the Bureau of Economic Analysis \citep{bea2026} and Congressional Budget Office \citep{cbo2022}, and equity risk premia from \citet{damodaran2026}."""

DWL_CHANNEL_THEORY = {
    "Switching Costs": r"Proprietary APIs, CUDA/cloud data gravity \citep{klemperer1987,farrell2007}",
    "Innovation Distortion": r"Duplicative frontier training, foreclosed R\&D \citep{aghion2005}",
    "Coordination Failures": r"Incompatible standards across vertical pairs \citep{cooper1988}",
    "Quality Degradation": r"Throttled interoperability and closed weights \citep{spence1975}",
    "Monopoly Pricing": r"Upstream Lerner-implied markups (HW {hw_markup:.0f}\%, Cloud {cl_markup:.0f}\%) \citep{harberger1954}",
}

TRIGGER_WATCHLIST_ROWS = [
    (1, "Frontier-lab funding stress", "Private/post-IPO valuation, tenor, debt terms",
     "Down-round, pulled raise, or debt conversion"),
    (2, "Conditional tranche lapse", "Milestone drawdown filings (\\${cond_tranches_b:.0f}B unbooked)",
     "Milestone deadline passes without drawdown"),
    (3, "Neocloud refinancing failure", "GPU-backed credit spreads and maturity rolls",
     "Failed maturity roll or collateral haircut jump"),
    (4, "Credit spread contagion", "Single-name 5Y CDS and agency ratings",
     "Second infrastructure issuer widens $>200$~bp"),
    (5, "Hyperscaler capex retrenchment", "Quarterly capex guidance across Big Four",
     "Two or more hyperscalers cut guidance jointly"),
]

POLICY_SEQUENCING_SPECS = [
    ("1. Circular-deal disclosure", "Round-trip opacity \\& off-book guarantees",
     "burst", "Circular-deal disclosure & margin rules", "SEC / FASB / FTC"),
    ("2. GPU-lending caps", "Procyclical collateralized leverage",
     "burst", "GPU-collateral lending caps", "Fed / OCC / FSOC / BIS"),
    ("3. Antitrust enforcement", "Tying, exclusives \\& Lerner-implied markups",
     "dwl", "Antitrust Enforcement", "DOJ / FTC / EC DG COMP"),
    ("4. API interoperability", "Switching costs \\& platform lock-in",
     "dwl", "API Interoperability Mandate", "FTC / NIST / EU DMA"),
]


def render_bibliography_tex(vintage_month_year: str, gdp_b: float, erp_pct: float) -> str:
    """Renders the 49-entry natbib bibliography with live institutional vintage anchors."""
    v_tilde = vintage_month_year.replace(" ", "~")
    return rf"""\renewcommand{{\refname}}{{}}
\section*{{References}}
\label{{sec:references}}

\begin{{thebibliography}}{{99}}

\bibitem[Adrian(2026)]{{imf2026}}
Adrian, T. (International Monetary Fund, Monetary and Capital Markets Department). (2026).
Remarks on AI debt and leverage: major tech firms are ``starting to leverage up,'' with a potential maturity mismatch between physical-asset duration and financing duration (IMF Global Financial Stability communications).
Available at \url{{https://www.imf.org/en/Publications/GFSR}}. Retrieved {v_tilde}.

\bibitem[Aghion et~al.(2005)]{{aghion2005}}
Aghion, P., Bloom, N., Blundell, R., Griffith, R., \& Howitt, P. (2005).
Competition and innovation: An inverted-U relationship.
\emph{{Quarterly Journal of Economics}}, \emph{{120}}(2), 701--728.

\bibitem[Agrawal et~al.(2018)]{{agrawal2018}}
Agrawal, A., Gans, J., \& Goldfarb, A. (2018).
\emph{{Prediction machines: The simple economics of artificial intelligence}}.
Harvard Business Review Press.

\bibitem[Agrawal et~al.(2019)]{{agrawal2019}}
Agrawal, A., Gans, J., \& Goldfarb, A. (Eds.). (2019).
\emph{{The economics of artificial intelligence: An agenda}}.
University of Chicago Press.

\bibitem[Baker(2019)]{{baker2019}}
Baker, J.~B. (2019).
\emph{{The antitrust paradigm}}.
Harvard University Press.

\bibitem[Bakos and Brynjolfsson(2000)]{{bakos2000}}
Bakos, Y., \& Brynjolfsson, E. (2000).
Bundling and competition on the Internet.
\emph{{Marketing Science}}, \emph{{19}}(1), 63--82.

\bibitem[Bank for International Settlements(2026)]{{bis2026}}
Bank for International Settlements. (2026).
\emph{{Annual economic report 2026}}, Chapter~I (``Progress and peril,'' published June~28, 2026; Graph~13 on circular AI financing).
Available at \url{{https://www.bis.org/publ/arpdf/ar2026e1.pdf}}. Retrieved {v_tilde}.

\bibitem[Bardoscia et~al.(2015)]{{bardoscia2015}}
Bardoscia, M., Battiston, S., Caccioli, F., \& Caldarelli, G. (2015).
DebtRank: A microscopic foundation for shock propagation.
\emph{{PLOS ONE}}, \emph{{10}}(6), e0130406.

\bibitem[Battiston et~al.(2012)]{{battiston2012}}
Battiston, S., Puliga, M., Kaushik, R., Tasca, P., \& Caldarelli, G. (2012).
DebtRank: Too central to fail? Financial networks, the FED and systemic risk.
\emph{{Scientific Reports}}, \emph{{2}}, 541.

\bibitem[Beno\^it and Krishna(1985)]{{benoit1985}}
Beno\^it, J.-P., \& Krishna, V. (1985).
Finitely repeated games.
\emph{{Econometrica}}, \emph{{53}}(4), 905--922.

\bibitem[Brynjolfsson et~al.(2021)]{{brynjolfsson2021}}
Brynjolfsson, E., Rock, D., \& Syverson, C. (2021).
The productivity J-curve.
\emph{{American Economic Journal: Macroeconomics}}, \emph{{13}}(1), 333--372.

\bibitem[Brynjolfsson et~al.(2025)]{{brynjolfsson2025}}
Brynjolfsson, E., Li, D., \& Raymond, L.~R. (2025).
Generative AI at work.
\emph{{Quarterly Journal of Economics}}, \emph{{140}}(2), 889--942.

\bibitem[Carroll et~al.(2011)]{{carroll2011}}
Carroll, C.~D., Otsuka, M., \& Slacalek, J. (2011).
How large are housing and financial wealth effects? A new approach.
\emph{{Journal of Money, Credit and Banking}}, \emph{{43}}(1), 55--79.

\bibitem[Chodorow-Reich et~al.(2021)]{{chodorowreich2021}}
Chodorow-Reich, G., Nenov, P.~T., \& Simsek, A. (2021).
Stock market wealth and the real economy: A local labor market approach.
\emph{{American Economic Review}}, \emph{{111}}(5), 1613--1657.

\bibitem[Congressional Budget Office(2022)]{{cbo2022}}
Congressional Budget Office. (2022).
Cost estimate for the CHIPS and Science Act (H.R.~4346, July~21, 2022).
Available at \url{{https://www.cbo.gov/system/files/2022-07/hr4346_chip.pdf}}. Retrieved {v_tilde}.

\bibitem[Cooper and John(1988)]{{cooper1988}}
Cooper, R., \& John, A. (1988).
Coordinating coordination failures in Keynesian models.
\emph{{Quarterly Journal of Economics}}, \emph{{103}}(3), 441--463.

\bibitem[Cr\'emer et~al.(2019)]{{cremer2019}}
Cr\'emer, J., de Montjoye, Y.-A., \& Schweitzer, H. (2019).
\emph{{Competition policy for the digital era}}.
European Commission, Directorate-General for Competition.
Available at \url{{https://data.europa.eu/doi/10.2763/407537}}. Retrieved {v_tilde}.

\bibitem[Damodaran(2026)]{{damodaran2026}}
Damodaran, A. (2026).
Implied equity risk premium dataset, Stern School of Business, New York University ({vintage_month_year} implied ERP {erp_pct:.2f}\%; end-2025 base 4.18\%).
Available at \url{{https://pages.stern.nyu.edu/~adamodar/}}. Retrieved {v_tilde}.

\bibitem[David(1990)]{{david1990}}
David, P.~A. (1990).
The dynamo and the computer.
\emph{{American Economic Review}}, \emph{{80}}(2), 355--361.

\bibitem[European Commission(2022)]{{eu2022}}
European Commission. (2022).
Regulation (EU) 2022/1925 (Digital Markets Act).
Available at \url{{https://eur-lex.europa.eu/eli/reg/2022/1925}}. Retrieved {v_tilde}.

\bibitem[Farrell and Klemperer(2007)]{{farrell2007}}
Farrell, J., \& Klemperer, P. (2007).
Coordination and lock-in: Competition with switching costs and network effects.
In M.~Armstrong \& R.~Porter (Eds.), \emph{{Handbook of industrial organization}} (Vol.~3, pp.~1967--2072). North-Holland.

\bibitem[Federal Trade Commission(2025)]{{ftc2025}}
Federal Trade Commission. (2025).
\emph{{Partnerships between cloud service providers and AI developers}}, Section~6(b) staff report (issued January~2025).
Available at \url{{https://www.ftc.gov/system/files/ftc_gov/pdf/p246201_aipartnerships6breport_redacted.pdf}}. Retrieved {v_tilde}.

\bibitem[Friedman(1971)]{{friedman1971}}
Friedman, J.~W. (1971).
A non-cooperative equilibrium for supergames.
\emph{{Review of Economic Studies}}, \emph{{38}}(1), 1--12.

\bibitem[Greenwood et~al.(2019)]{{greenwood2019}}
Greenwood, R., Shleifer, A., \& You, Y. (2019).
Bubbles for Fama.
\emph{{Journal of Financial Economics}}, \emph{{131}}(1), 20--43.

\bibitem[Hagiu and Wright(2025)]{{hagiu2025}}
Hagiu, A., \& Wright, J. (2025).
Artificial intelligence and competition policy.
\emph{{International Journal of Industrial Organization}}, \emph{{103}}, 103134.

\bibitem[Harberger(1954)]{{harberger1954}}
Harberger, A.~C. (1954).
Monopoly and resource allocation.
\emph{{American Economic Review}}, \emph{{44}}(2), 77--87.

\bibitem[Harsanyi and Selten(1988)]{{harsanyi1988}}
Harsanyi, J.~C., \& Selten, R. (1988).
\emph{{A general theory of equilibrium selection in games}}.
MIT Press.

\bibitem[International Data Corporation(2026)]{{idc2026}}
International Data Corporation. (2026).
Worldwide AI and Automation Spending Guide (29\% 2024--2028 CAGR) and FutureScape 2026 (32\% five-year AI IT spending CAGR; 30\% central calibration).

\bibitem[International Energy Agency(2026)]{{iea2026}}
International Energy Agency. (2026).
\emph{{Electricity 2026}} demand analysis (data-center consumption 485~TWh in 2025 toward $\sim$950~TWh by 2030).
Available at \url{{https://www.iea.org/reports/electricity-2026/demand}}. Retrieved {v_tilde}.

\bibitem[International Monetary Fund(2026)]{{imf2026b}}
International Monetary Fund. (2026).
\emph{{World economic outlook update, January 2026}} (3.3\% global growth baseline with AI valuation-correction risk assessment).
Available at \url{{https://www.imf.org/en/publications/weo}}. Retrieved {v_tilde}.

\bibitem[Klein et~al.(1978)]{{klein1978}}
Klein, B., Crawford, R.~G., \& Alchian, A.~A. (1978).
Vertical integration, appropriable rents, and the competitive contracting process.
\emph{{Journal of Law and Economics}}, \emph{{21}}(2), 297--326.

\bibitem[Klemperer(1987)]{{klemperer1987}}
Klemperer, P. (1987).
Markets with consumer switching costs.
\emph{{Quarterly Journal of Economics}}, \emph{{102}}(2), 375--394.

\bibitem[Korinek and Vipra(2025)]{{korinek2025}}
Korinek, A., \& Vipra, J. (2025).
Concentrating intelligence: Scaling and market structure in artificial intelligence.
\emph{{Economic Policy}}, \emph{{40}}(121), 225--256.

\bibitem[Kr\"amer et~al.(2020)]{{kramer2020}}
Kr\"amer, J., Senellart, P., \& de Streel, A. (2020).
Making data portability more effective for the digital economy.
Centre on Regulation in Europe (CERRE) Report, June~2020.

\bibitem[Lipsey and Lancaster(1956)]{{lipsey1956}}
Lipsey, R.~G., \& Lancaster, K. (1956).
The general theory of second best.
\emph{{Review of Economic Studies}}, \emph{{24}}(1), 11--32.

\bibitem[Noy and Zhang(2023)]{{noy2023}}
Noy, S., \& Zhang, W. (2023).
Experimental evidence on the productivity effects of generative AI.
\emph{{Science}}, \emph{{381}}, 187--192.

\bibitem[Ofek and Richardson(2003)]{{ofek2003}}
Ofek, E., \& Richardson, M. (2003).
DotCom mania: The rise and fall of Internet stock prices.
\emph{{Journal of Finance}}, \emph{{58}}(3), 1113--1137.

\bibitem[Phillips et~al.(2011)]{{phillips2011}}
Phillips, P.~C.~B., Wu, Y., \& Yu, J. (2011).
Explosive behavior in the 1990s Nasdaq: When did exuberance escalate asset values?
\emph{{International Economic Review}}, \emph{{52}}(1), 201--226.

\bibitem[Phillips et~al.(2015)]{{phillips2015}}
Phillips, P.~C.~B., Shi, S., \& Yu, J. (2015).
Testing for multiple bubbles.
\emph{{International Economic Review}}, \emph{{56}}(4), 1043--1078.

\bibitem[PwC(2026)]{{pwc2026}}
PwC. (2026).
\emph{{Global Data Center Outlook 2026--2050}} (Oxford Economics modeling; \$31.6T central cumulative data-center capex projection).
Available at \url{{https://www.datacenterfrontier.com/machine-learning/article/55403120/pwc-maps-316-trillion-ai-data-center-buildout-through-2050}}. Retrieved {v_tilde}.

\bibitem[Saltelli et~al.(2010)]{{saltelli2010}}
Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M., \& Tarantola, S. (2010).
Variance based sensitivity analysis of model output: Design and estimator for the total sensitivity index.
\emph{{Computer Physics Communications}}, \emph{{181}}(2), 259--270.

\bibitem[Scherer and Ross(1990)]{{scherer1990}}
Scherer, F.~M., \& Ross, D. (1990).
\emph{{Industrial market structure and economic performance}} (3rd ed.).
Houghton Mifflin.

\bibitem[Shapiro and Varian(1999)]{{shapiro1999}}
Shapiro, C., \& Varian, H.~R. (1999).
\emph{{Information rules: A strategic guide to the network economy}}.
Harvard Business School Press.

\bibitem[Shapley(1953)]{{shapley1953}}
Shapley, L.~S. (1953).
A value for $n$-person games.
In H.~W.~Kuhn \& A.~W.~Tucker (Eds.), \emph{{Contributions to the theory of games}} (Vol.~2, pp.~307--317). Princeton University Press.

\bibitem[Shleifer and Vishny(1992)]{{shleifer1992}}
Shleifer, A., \& Vishny, R.~W. (1992).
Liquidation values and debt capacity: A market equilibrium approach.
\emph{{Journal of Finance}}, \emph{{47}}(4), 1343--1366.

\bibitem[Spence(1975)]{{spence1975}}
Spence, A.~M. (1975).
Monopoly, quality, and regulation.
\emph{{Bell Journal of Economics}}, \emph{{6}}(2), 417--429.

\bibitem[Sutton(1991)]{{sutton1991}}
Sutton, J. (1991).
\emph{{Sunk costs and market structure}}.
MIT Press.

\bibitem[U.S.~Bureau of Economic Analysis(2026)]{{bea2026}}
U.S.~Bureau of Economic Analysis. (2026).
National Income and Product Accounts: current-dollar U.S.\ GDP (\${gdp_b:,.1f}B SAAR).
Available at \url{{https://www.bea.gov}}. Retrieved {v_tilde}.

\bibitem[Williamson(1985)]{{williamson1985}}
Williamson, O.~E. (1985).
\emph{{The economic institutions of capitalism: Firms, markets, relational contracting}}.
Free Press.

\end{{thebibliography}}"""
