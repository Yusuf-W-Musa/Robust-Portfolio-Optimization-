# Robust Portfolio Optimization Under Financial Market Uncertainty

**An empirical analysis of US industry portfolios (1980–2025)**  
DAMO600 — Prescriptive Analytics · Group 8 · Master of Data Analytics · University of Niagara Falls Canada

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![Gurobi](https://img.shields.io/badge/Gurobi-13.0.3-9C2020) ![SciPy](https://img.shields.io/badge/SciPy%20%2F%20HiGHS-Optimization-4477AA) ![Streamlit](https://img.shields.io/badge/Streamlit-Decision%20Support-FF4B4B?logo=streamlit&logoColor=white)

## Executive summary

Can accounting explicitly for expected-return estimation uncertainty improve portfolio decisions relative to conventional mean–variance optimization? This project develops, verifies and evaluates three convex portfolio models and a separate mixed-integer policy extension using historical US industry returns. An interactive Streamlit research prototype turns optimal percentage weights into capital allocations while exposing investor-policy parameters and solver diagnostics.

The primary Gurobi experiment found that ellipsoidal robustness improved observed risk-adjusted performance over Markowitz, but the difference was **not statistically significant** at 5%. Equal weighting achieved the highest observed CAGR and Sharpe ratio. Robust optimization offers conditional protection against specified estimation errors, not guaranteed investment performance.

| Research scope | Verified evidence |
|---|---:|
| Historical sample | 1980–2025 (46 years) |
| Industry portfolios | 49 |
| Daily observations | 11,595 |
| Individual industry return values | 568,155 |
| Out-of-sample trading sessions | 6,539 |
| Monthly decisions per strategy | 312 |
| Primary Gurobi optimization solves | 936 |
| Data quality / continuous verification checks | 13/13 · 15/15 |

## Contents

- [Business problem and research questions](#business-problem-and-research-questions)
- [Data and experimental design](#data-and-experimental-design)
- [Mathematical framework](#mathematical-framework)
- [Empirical results](#empirical-results)
- [Statistical inference](#statistical-inference)
- [Stress testing and integer optimization](#stress-testing-and-integer-optimization)
- [Decision-support application](#decision-support-application)
- [Repository structure](#repository-structure)
- [Installation and reproduction](#installation-and-reproduction)
- [Verification and evidence](#verification-and-evidence)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Contributors and references](#contributors-and-references)

## Business problem and research questions

Portfolio managers allocate capital before future returns are observed. Mean–variance optimization treats estimated expected returns and covariances as fixed inputs, although sampling errors and changing market conditions can make these estimates unreliable. Optimized portfolios may consequently become concentrated, unstable or expensive to rebalance.

The primary research question is whether robust optimization improves risk-adjusted performance relative to conventional Markowitz optimization. Secondary questions examine downside resilience, allocation stability, concentration, turnover, uncertainty geometry and the price of robustness. The operational goal is to determine portfolio **weights**, not a fixed amount of capital.

The work is a related mean–variance extension of Kovalenko, Conlon and Cotter's (2026) robust Expected Shortfall and Omega Ratio application, not a direct replication of those models.

## Data and experimental design

| Dataset | Source and role |
|---|---|
| [49 Industry Portfolios — Daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip) | Value-weighted industry returns; asset universe |
| [Fama–French Research Data Factors — Daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip) | Market excess return, SMB, HML and risk-free return |

Source: [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The frozen experiment uses archives acquired on December 4, 2026 (UTC); SHA-256 hashes, source URLs and file sizes are recorded in `data/raw/acquisition_manifest.json` and `outputs/run_manifest.json`.

The data audit checks the source headers, numeric validity, missing-value indicators, duplicate dates, cross-dataset alignment and NYSE trading sessions. No records were imputed or removed within the selected study period. Returns are converted from percentage points to decimal simple returns after source inspection. The research assets are industry portfolios rather than directly tradable securities.

| Period | Purpose |
|---|---|
| 1980–1989 | Exploratory development and model design |
| 1990–1999 | Chronological calibration |
| 2000–2025 | Frozen out-of-sample comparison |

The backtest estimates parameters using the preceding five calendar years of daily returns, excluding the last prior trading session, and rebalances monthly. Weights drift with realized daily returns between rebalances. The base case charges 10 basis points per dollar of total traded notional (L1 weight change), excluding entry/exit costs, taxes, instrument fees and market impact. Market returns are a reference without modeled trading friction. Risk aversion is 2 and positive uncertainty strength is 0.5 for both robust models, selected from the original calibration grids. A subsequent zero-uncertainty diagnostic is reported separately.

## Mathematical framework

Let $x$ denote the vector of 49 portfolio weights, $\hat\mu$ the estimated annual mean return vector, $\Sigma$ the annual return covariance, $\lambda$ risk aversion, $k$ uncertainty strength and $c$ the maximum industry weight. All continuous models require $\mathbf{1}^T x=1$ and $0\leq x_i\leq c$.

A five-lag Newey–West estimator supplies the covariance $V$ of annual mean-estimation error; $s_i=\sqrt{V_{ii}}$ and $AA^T=V$. This is distinct from the covariance of realized returns, $\Sigma$.

### Nominal Markowitz — convex QP

$$\max_x\; \hat\mu^T x-\lambda x^T\Sigma x$$

### Robust box — max–min / convex QP

For bounded mean errors $|\mu_i-\hat\mu_i|\leq k s_i$, the exact long-only robust counterpart is

$$\max_x\; (\hat\mu-ks)^T x-\lambda x^T\Sigma x.$$

### Robust ellipsoid — convex QCP / conic formulation

For $\mu=\hat\mu+Au$ with $\|u\|_2\leq k$, the inner worst-case mean gives

$$\max_x\; \hat\mu^T x-k\|A^T x\|_2-\lambda x^T\Sigma x.$$

The norm term is represented by a second-order cone in the solver. Both robust models recover the nominal model at $k=0$. Covariance is held fixed at each decision and separately stressed, rather than jointly robustified.

### Integer selection — MIQP

A binary selection variable $y_i$ enforces conditional minimum and maximum weights and a maximum portfolio cardinality $m$:

$$\ell y_i\leq x_i\leq c y_i,\qquad \sum_i y_i\leq m,\qquad y_i\in\{0,1\}.$$

The nominal and box objectives support this extension. Capped linear return maximization and continuous QP serve as additional single-date comparators. Equal weighting and the broad market provide non-optimized historical benchmarks.

## Empirical results

**Frozen primary Gurobi experiment, 2000–2025.**

| Strategy | CAGR | Annual volatility | Sharpe | Maximum drawdown | End index (start = 100) |
|---|---:|---:|---:|---:|---:|
| Equal weight | **10.04%** | **19.49%** | **0.4926** | −57.35% | **1,203.54** |
| Markowitz | 8.82% | 23.58% | 0.3970 | −61.76% | 899.22 |
| Robust box | 8.56% | 22.18% | 0.3971 | −58.64% | 846.23 |
| Robust ellipsoid | 9.33% | 21.69% | 0.4334 | −58.18% | 1,015.36 |
| Market | 8.31% | 19.66% | 0.4088 | **−54.57%** | 795.77 |

![Historical growth of a normalized portfolio](outputs/figures/test_wealth.png)

*Source: saved primary experiment. Portfolio strategy returns reflect the assumed proportional trading costs.*

Ellipsoidal robustness led the three optimized models on observed CAGR and Sharpe, while equal weighting led overall. Box robustness reduced volatility relative to Markowitz but sacrificed compound return. The market benchmark had the smallest full-period drawdown. These observations do not establish future dominance.

## Statistical inference

For strategy $j$, define daily net excess return $e_{j,t}$, population mean $m_j=E[e_{j,t}]$, standard deviation $s_j^{(e)}=\sqrt{\operatorname{Var}(e_{j,t})}$ and annualized Sharpe $S_j=\sqrt{252}\,m_j/s_j^{(e)}$. For each parameter difference below, the null is zero and the two-sided alternative is nonzero.

| Population difference | Estimate | Holm-adjusted p | Decision at 5% |
|---|---:|---:|---|
| $S_B-S_M$ | +0.00005 | 0.9986 | Fail to reject |
| $S_E-S_M$ | +0.03641 | 0.1867 | Fail to reject |
| $252(m_B-m_M)$ | −0.00556 | 0.8518 | Fail to reject |
| $252(m_E-m_M)$ | +0.00038 | 0.9494 | Fail to reject |

Paired delta-method/HAC inference accounts for contemporaneous dependence and short-run serial dependence in strategy returns. The primary HAC lag is 21, with 63 as a sensitivity check; Holm adjustment is applied separately by metric and lag. The Sharpe comparisons are primary; annual excess mean comparisons are secondary. Pointwise 95% intervals are available in `outputs/tables/paired_HAC_inference.csv`.

![Sharpe differences and pointwise confidence intervals](outputs/figures/sharpe_difference_ci.png)

Failure to reject is not evidence of equivalence. The inference is asymptotic and does not fully account for market regime change or all model-selection uncertainty.

## Stress testing and integer optimization

Historical crisis episodes, transaction costs, estimation windows, rebalancing frequency, risk aversion and concentration restrictions are evaluated alongside controlled mean and covariance shocks. A single-date price-of-robustness analysis measures nominal model utility sacrificed; it is not realized return loss.

A 10% industry cap improves observed Sharpe in exploratory test-period comparisons, but adopting it as a new preferred strategy requires fresh validation. The separate calibration diagnostic shows that zero uncertainty had the highest validation Sharpe among the examined candidates. The original positive-uncertainty experiments remain intact to preserve their design.

![Price of robustness](outputs/figures/nominal_utility_loss.png)

The January 2000 integer extension evaluates nominal and box strategies with maximum cardinalities of 4, 6 and 8, a 2% minimum selected weight and a 25% cap. All six saved SciPy/HiGHS scenarios meet the absolute gap target, and all 12 integer checks pass, including exact four-of-49 enumeration (211,876 supports).

The matched four-industry robust box scenario was also solved locally with Gurobi. Both solvers reported objective `0.2537933940028508`; the Gurobi absolute gap was approximately `5.94e-08`, below the `2e-05` acceptance limit. The optimal four industries were Communication, Computer Software, Computers and Electrical Equipment, each at 25%. This verifies that particular scenario, not all six Gurobi integer reruns or a 26-year integer backtest.

## Decision-support application

**Robust Portfolio Lab** is a local Streamlit research application with five workspaces:

| Workspace | Function |
|---|---|
| Research Overview | Saved historical strategy performance, growth and drawdowns |
| Market Intelligence | Industry returns, volatility, rolling estimates and correlations |
| Portfolio Optimizer | Interactive Gurobi/SciPy optimization, policy constraints and capital allocation |
| Stress & Sensitivity | Saved crisis and sensitivity comparisons, price of robustness and integer experiments |
| Methods & Governance | Formulations, inference, solver evidence, safeguards and references |

Choose a historical decision month, model, solver, estimation window, risk aversion, uncertainty strength and industry cap. Nominal and box models also support integer selection. Accepted solutions expose the solver status and validation certificate. Capital changes rescale accepted weights without requiring a new optimization; policy changes require a new solve. Monetary allocations reconcile to cents and can be exported to CSV.

The application is currently local. No public deployment or live investment service is claimed.

## Repository structure

```text
Robust-Portfolio-Optimization/
├── README.md
├── requirements.txt
├── .gitignore
├── Robust_Portfolio_Optimization.ipynb
├── app/
│   ├── __init__.py
│   ├── data_access.py
│   ├── engine.py
│   └── streamlit_app.py
├── data/
│   ├── raw/                  # Source archives and acquisition manifest
│   └── processed/            # Validated returns, factors, industry lookup
├── outputs/
│   ├── figures/
│   ├── tables/
│   ├── run_manifest.json
│   ├── integer_extension_manifest.json
│   └── app_engine_test_log.txt
├── tests/
│   └── test_app_engine.py
├── docs/
│   └── REPRODUCIBILITY.md
└── documents/                
```

Raw and row-level data may be omitted from a published repository; in that case run the notebook to generate the required local inputs and outputs before opening the app. The README links to figures from the distributed project; retain those figures if permitted for publication. See [reproducibility notes](docs/REPRODUCIBILITY.md).

## Installation and reproduction

The original primary run used Python 3.13.14 on Windows with Gurobi 13.0.3. The supplied `requirements.txt` records core package versions and supported Streamlit/Plotly ranges.

From the project root, create an isolated environment (Windows PowerShell example):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Alternatively, use the virtual environment already configured for the project. On macOS/Linux, activate with `source .venv/bin/activate`.

### Reproduce the analysis

1. Preserve the frozen raw archives and saved outputs separately if exact historical reproduction is required.
2. Start JupyterLab with `python -m jupyter lab`, or open `Robust_Portfolio_Optimization.ipynb` in VS Code and select the project environment.
3. Restart the kernel and run all cells in sequence. The notebook reuses existing source ZIPs or downloads them when absent, validates the data and regenerates analysis outputs.
4. Inspect the backend, quality gate, verification checks, calibration, performance and solver logs. Do not overwrite the archival primary run without retaining its manifest and outputs.

Gurobi is used when its Python package and license initialize successfully; SciPy solves continuous models when it is unavailable, and the integer fallback uses SciPy/HiGHS outer approximation. A solve-time error is not silently treated as a successful Gurobi solve. Solver-specific numerical differences are possible; a newly downloaded data vintage may also differ from the original snapshot. Exact reproduction requires the matching source hashes and configurations.

### Run the application

With the processed data and saved notebook results present:

```powershell
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). Stop with `Ctrl+C`. The app reads saved outputs without overwriting the research experiment.

### Run regression tests

```powershell
python tests/test_app_engine.py
```

The seven regression tests passed in the original build and in the local environment with Gurobi detected; the explicit integer regression test uses SciPy. Separate local interface tests exercised Gurobi continuous and integer models, allocation constraints and CSV export.

## Verification and evidence

| Artifact | Evidence |
|---|---|
| `outputs/tables/quality_gate.csv` | 13 data quality checks |
| `outputs/tables/solver_verification.csv` | 15 mathematical/solver checks |
| `outputs/tables/test_solver_audit.csv` | 312 solves per optimized model; max gap bounds and solve times |
| `outputs/tables/validation_calibration.csv` | Original chronological calibration |
| `outputs/tables/test_performance.csv` | Primary comparative performance |
| `outputs/tables/paired_HAC_inference.csv` | Estimates, confidence intervals and adjusted p-values |
| `outputs/tables/historical_stress.csv` | Historical episode performance |
| `outputs/tables/strategy_sensitivity.csv` | Operational parameter sensitivities |
| `outputs/tables/integer_verification.csv` | 12 saved integer checks |
| `outputs/tables/integer_policy_comparison.csv` | Single-date integer experiment and bounds |
| `outputs/run_manifest.json` | Primary Gurobi run provenance |
| `outputs/integer_extension_manifest.json` | Separate SciPy/HiGHS integer run provenance |

All 936 primary optimization solves returned Gurobi OPTIMAL and passed independent numerical checks. Maximum continuous gap bounds were approximately `3.13e-09` (Markowitz), `2.16e-09` (box), and `3.77e-06` (ellipsoid), against an absolute target of `2e-05`. The independent gap certificate checks the mathematical objective, not the quality of future financial predictions.

## Limitations and responsible use

- Robustness is conditional on the specified mean uncertainty set. No statistical coverage or realized-loss guarantee is implied.
- The historical panel is US equity industry research portfolios and can be revised; it is not a point-in-time investable instrument universe.
- Costs are illustrative, the objectives are mean–variance utilities, and covariance uncertainty is separately stressed rather than jointly optimized.
- Historical optimization can concentrate allocations, and past performance is not a guarantee of future results. Policy selection after observing test results requires fresh validation.
- Production use would require instrument mapping, suitability and ethical mandate review, licensing, independent validation, monitoring, risk limits and human authorization.

This project is an academic research prototype, not a personalized investment recommendation or trading system.

## Contributors and references

Developed by **Group 8**, DAMO600 — Prescriptive Analytics, Master of Data Analytics, University of Niagara Falls Canada, December 2026.

- DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *The Review of Financial Studies, 22*(5), 1915–1953. https://doi.org/10.1093/rfs/hhm075
- French, K. R. (n.d.). [Data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). Dartmouth College.
- Goldfarb, D., & Iyengar, G. (2003). Robust portfolio selection problems. *Mathematics of Operations Research, 28*(1), 1–38. https://doi.org/10.1287/moor.28.1.1.14260
- Kovalenko, I., Conlon, T., & Cotter, J. (2026). Active portfolio management using robust optimization. *Annals of Operations Research, 366*, 47–77. https://doi.org/10.1007/s10479-025-06757-8
- Markowitz, H. (1952). Portfolio selection. *The Journal of Finance, 7*(1), 77–91. https://doi.org/10.1111/j.1540-6261.1952.tb01525.x
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica, 55*(3), 703–708. https://doi.org/10.2307/1913610

Technical documentation: [Gurobi Optimizer](https://docs.gurobi.com/), [SciPy](https://docs.scipy.org/), [Streamlit](https://docs.streamlit.io/).

**Publication and licensing:** The source data and third-party dependencies are governed by their respective terms. Public redistribution and a code license have not been confirmed. Obtain group and academic approval and review the data-provider and solver terms before publishing.