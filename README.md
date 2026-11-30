# Kalman Filter State-Space Models for Trading and Risk

**Time-varying CAPM betas, dynamic hedge ratios and cointegration pairs trading, with a Kalman filter written from scratch in NumPy and tested against known truth, real data and a 19-year walk-forward backtest**

**Python · NumPy · SciPy · statsmodels · arch · pandas · yfinance · Ken French data library**

---

## Executive Summary

A stock's market beta is not constant, yet most hedging and risk models treat it as a single number. This project models CAPM alpha and beta as latent random walks and estimates them with a **Kalman filter and RTS smoother written from scratch in NumPy**. The noise variances are fitted by maximum likelihood. The filter is tested against static OLS and a 252-day rolling window in three settings: a Monte Carlo with known true beta, 20 years of daily data on five large-cap US stocks (5,030 observations), and a **walk-forward pairs-trading backtest on 25 stocks over 38 out-of-sample windows (2007–2025)**. With the truth known, the Kalman filter tracks beta **5.1× more accurately than static OLS** and wins every replication. In live-style pairs trading, it **cuts maximum drawdown from 39.4% to 11.7%** against a static hedge. Neither strategy is profitable after costs, however, and a random-pairs placebo does no worse; the project reports both.

## Key Highlights

- **From-scratch state-space engine.** Covers univariate and 10-state multivariate Kalman filters, Gaussian likelihood by prediction-error decomposition, Nelder–Mead MLE and a Rauch–Tung–Striebel smoother. No state-space library is used.
- **Validated where the truth is known.** In 20 Monte Carlo replications with MLE re-fitted each time, beta-tracking RMSE is 0.235 (Kalman) vs 0.421 (rolling) vs 1.189 (static). The Kalman filter wins 100% of replications, and its innovations pass the normality and whiteness tests (Jarque–Bera p = 0.98, Ljung–Box p = 0.37).
- **An edge that shrinks where it matters.** A 5.1× advantage in beta accuracy becomes only 1.41× in return prediction, because idiosyncratic noise sets a floor that no beta estimator can beat.
- **Walk-forward pairs trading with honest controls.** The study adds a 10 bps per-leg cost model, a cost sweep, a random-pairs placebo, a block-bootstrap confidence interval and a market-beta check. All parameters are fitted on formation data only.
- **Volatility and risk layer.** Five GARCH-family models are fitted to each of five stocks, alongside Kupiec-tested VaR, DCC-GARCH correlations, Fama–French three-factor regressions and historical stress scenarios.
- **Failures reported, not hidden.** These include an MLE collapse that invalidated the first pairs backtest, real-data innovations that fail whiteness tests, and a hedging comparison that uses same-day information (see [Limitations](#limitations-and-critical-evaluation)).

### Results at a glance

| Test | Kalman filter | Benchmarks | Evidence type |
|---|---:|---|---|
| Beta-tracking RMSE, 20 reps × 5,000 days | **0.235** | Rolling 0.421 · Static 1.189 | Simulated, truth known |
| Beta MSE, 40 reps × 2,000 days | **0.057** | Best rolling window (63 d) 0.072 · Static 0.875 | Simulated, truth known |
| One-step return RMSE, AAPL | **1.4537** | Rolling 1.4602 · Static 1.4646 | Measured, real data |
| Mean standard error of AAPL beta | **0.199** (smoothed) | 0.282 (filtered) | Measured, real data |
| Pairs trading net Sharpe, 2007–2025 | **−0.06** | Static OLS hedge −0.46 | Measured, walk-forward |
| Pairs trading max drawdown | **−11.7%** | Static OLS hedge −39.4% | Measured, walk-forward |

---

## Contents

[Motivation](#problem-and-motivation) · [Data](#data) · [Project Map](#project-map) · [Methodology](#methodology) · [Results](#results) · [Limitations](#limitations-and-critical-evaluation)

## Problem and Motivation

A static OLS beta averages over every regime in the sample. A rolling window adapts, but its length is an arbitrary dial: short windows are noisy, long windows lag. A state-space model treats beta as a hidden process and lets the data decide, through maximum likelihood, how fast it moves. The practical stakes are hedge ratios, risk exposure and the spread in pairs trading, all of which are betas that drift.

## Research Questions

1. Does a Kalman filter recover a time-varying beta more accurately than static OLS or a rolling window, when the true beta is known?
2. Does better beta tracking translate into better return prediction on real data?
3. How much does the filtered beta move, and what does smoothing add?
4. Does a dynamic hedge ratio improve a cointegration pairs strategy out of sample, net of costs?
5. How well do GARCH-family models capture the volatility the constant-variance Kalman model leaves behind?

## Data

| Dataset | Detail |
|---|---|
| CAPM, hedging, volatility | Daily closes for AAPL, MSFT, JPM, XOM, KO and the S&P 500 index (`^GSPC`) from Yahoo Finance. 5,030 daily returns from 4 Jan 2006 to 31 Dec 2025 |
| Factor model | Fama–French daily Mkt-RF, SMB, HML and RF from the Ken French data library, aligned to the same 5,030 days |
| Pairs trading, walk-forward | 25 stocks in five sectors (banks, energy, consumer staples, utilities, retail), auto-adjusted closes from 3 Jan 2006 to 30 Dec 2025. SPY is used for the market-beta check |

## Project Map

| Notebook | Contents |
|---|---|
| `capital-asset-pricing-model-1.ipynb` | Kalman filter and MLE; five-stock real-data comparison; Monte Carlo with known beta; innovation diagnostics; Kalman gain; response variance |
| `capital-asset-pricing-model-2.ipynb` | ACF/PACF and Ljung–Box tests on returns, squared returns, and univariate and multivariate innovations |
| `capital-asset-pricing-model-3.ipynb` | RTS smoother (filtered vs smoothed beta); estimation-error Monte Carlo and window sweep; multivariate error precision matrix |
| `capital-asset-pricing-model-4.ipynb` | CAPM vs Fama–French three-factor model; historical and hypothetical stress tests |
| `capital-asset-pricing-model-5.ipynb` | ADF, ARIMA and ARCH-LM tests; five GARCH-family models; news impact; VaR with Kupiec backtests; volatility forecasts; DCC-GARCH |
| `hedge-ratio-estimation.ipynb` | Static, rolling, Kalman and DCC-GARCH hedge ratios; hedging effectiveness; calm vs crisis; Sharpe; hedged VaR and expected shortfall |
| `pairs-trading.ipynb` | Engle–Granger and Johansen tests; Kalman cointegrating coefficient; Diebold–Mariano tests; pairs simulation (exploratory) |
| `pairs-trading-2.ipynb` | Walk-forward pairs-trading backtest: 38 windows, costs, placebo, bootstrap |

## Methodology

### Pipeline

```mermaid
flowchart TD
    A["Yahoo Finance prices<br/>Ken French factors"] --> B["Daily returns<br/>5 stocks + S&P 500"]
    B --> C["State-space CAPM<br/>α_t, β_t as random walks"]
    C --> D["Kalman filter + MLE<br/>Nelder–Mead on log-variances"]
    D --> E["RTS smoother<br/>hindsight β for description only"]
    D --> F["Benchmarks<br/>static OLS, 252-day rolling"]
    F --> G["Monte Carlo with known β<br/>20–40 replications"]
    F --> H["Real-data comparison<br/>RMSE, Diebold–Mariano"]
    D --> I["Hedge ratios<br/>static / rolling / Kalman / DCC"]
    B --> J["GARCH family, VaR, DCC<br/>Fama–French, stress tests"]
    K["25 stocks, 5 sectors"] --> L["Walk-forward pairs trading<br/>1-yr formation → 6-mo trading × 38"]
    D --> L
```

### 1. State-space CAPM

For a stock's return $r_t$ and the market return $r_{m,t}$:

```math
\underbrace{r_t = \alpha_t + \beta_t\, r_{m,t} + \varepsilon_t}_{\text{observation}}, \qquad
\underbrace{\begin{pmatrix}\alpha_t \\ \beta_t\end{pmatrix} = \begin{pmatrix}\alpha_{t-1} \\ \beta_{t-1}\end{pmatrix} + \begin{pmatrix}\eta_t \\ \zeta_t\end{pmatrix}}_{\text{state: random walk}}
```

with $\varepsilon_t \sim N(0, \sigma^2_\varepsilon)$ and $(\eta_t, \zeta_t) \sim N\bigl(0, \mathrm{diag}(\sigma^2_\alpha, \sigma^2_\beta)\bigr)$. The design vector $Z_t = (1, r_{m,t})$ changes every day, so the model is linear Gaussian but time-varying.

**Filter.** With $a_{t|t-1} = a_{t-1|t-1}$ and $P_{t|t-1} = P_{t-1|t-1} + Q$:

```math
v_t = r_t - Z_t a_{t|t-1}, \quad
F_t = Z_t P_{t|t-1} Z_t^\top + \sigma^2_\varepsilon, \quad
K_t = P_{t|t-1} Z_t^\top / F_t, \quad
a_{t|t} = a_{t|t-1} + K_t v_t
```

**Estimation.** The three variances are found by maximising the prediction-error decomposition of the Gaussian log-likelihood,

```math
\ell(\theta) = -\tfrac{1}{2}\sum_{t>20}\left(\ln 2\pi + \ln F_t + \frac{v_t^2}{F_t}\right),
```

over log-variances with Nelder–Mead. Initialisation is diffuse ($P_0 = 10^4 I$, $a_0 = (0, 1)$), and the first 20 days are excluded from the likelihood to neutralise it.

**Smoother.** The RTS backward pass gives $a_{t|n}$, the hindsight estimate using all data. It is used for describing history only. Every prediction uses the one-step-ahead state $a_{t|t-1}$.

**Multivariate model.** All five stocks are stacked into a 10-state model (five alphas, five betas). The alphas are held constant, each beta has its own random-walk variance, and the error covariance $R$ is fixed at the covariance of static-OLS residuals.

**Benchmarks.** Static OLS uses an expanding window when predicting. The rolling OLS uses the previous 252 days. Both, like the Kalman filter, predict day $t$ using only information up to day $t-1$ plus the same-day market return.

### 2. Simulation design

Market returns are drawn from $N(0, \hat\sigma_m^2)$, and the true beta follows a random walk starting at 1. Its variance, and the noise variance, are set to AAPL's MLE values (in the main study, $\hat\sigma^2_\varepsilon = 2.13$ and $\hat\sigma^2_\beta = 1.94\times10^{-3}$). The Kalman filter's MLE is **re-run on every simulated path**, so its estimates are not given the true parameters.

### 3. Volatility and risk

- **Pre-tests:** ADF (all return series stationary), ARIMA order by AIC, ARCH-LM (ARCH effects present for all five stocks, p < 0.001).
- **Models:** GARCH, GJR-GARCH, TGARCH, APARCH and EGARCH, each (1,1) with an AR(1) mean and Student-t errors, compared on AIC, BIC and out-of-sample one-day volatility forecasts against the |return| proxy.
- **VaR:** rolling one-day 95% and 99% VaR from GJR-GARCH-t, backtested with the Kupiec proportion-of-failures test over two windows: 4,030 days (refit every 50 days) and the last 500 days (refit every 25 days).
- **DCC-GARCH:** two-step estimation on GARCH-standardised residuals.

### 4. Walk-forward pairs trading

| Step | Rule |
|---|---|
| Universe | Banks: JPM, BAC, C, WFC, USB, PNC · Energy: XOM, CVX, COP, OXY · Staples: KO, PEP, PG, CL, KMB · Utilities: DUK, SO, AEP, ED, XEL · Retail: HD, LOW, WMT, TGT, COST |
| Windows | 252-day formation, then 126-day trading; 38 windows, rolling forward by 126 days |
| Pair selection | Same-sector pairs only; Engle–Granger p < 0.05 on log prices; spread half-life between 5 and 60 days; up to 5 pairs per window, lowest p-value first |
| Kalman hedge | State $(\beta_t, \alpha_t)$ on log prices, with $Q = \frac{\delta}{1-\delta} I$. $\delta \in \{10^{-4}, 10^{-5}, 10^{-6}, 10^{-7}\}$ is chosen by formation-window Sharpe; $R$ is the variance of the formation OLS residuals. Both are fixed before trading starts |
| Signal | $z_t = v_t/\sqrt{F_t}$ from the one-step prediction error. Enter at $\lvert z\rvert > 2$, exit at $\lvert z\rvert < 0.5$, stop at $\lvert z\rvert > 4$, time stop at 2 × half-life |
| Execution | Signals use closing prices, and P&L is earned with a two-day lag (conservative). Positions are flat before each window ends. Each pair is gross-normalised to $1 + \lvert\beta\rvert$, and pairs are equally weighted |
| Costs | 10 bps per leg per trade (5 commission + 5 slippage); sweep over 0–20 bps |
| Baseline | The same pairs with a static formation-window OLS hedge ratio |

## Results

### A. Dynamic beta on real data

| Stock | Static β | Rolling β range | Kalman β range | RMSE static | RMSE rolling | RMSE Kalman |
|---|---:|---|---|---:|---:|---:|
| AAPL | 1.073 | 0.40 – 1.64 | 0.25 – 2.46 | 1.4646 | 1.4602 | **1.4537** |
| MSFT | 1.043 | 0.70 – 1.50 | 0.68 – 1.52 | 1.1655 | 1.1552 | **1.1537** |
| JPM | 1.375 | 0.59 – 2.45 | −0.64 – 5.36 | 1.6184 | **1.5821** | 1.6045 |
| XOM | 0.891 | 0.14 – 1.31 | −0.90 – 2.45 | 1.2819 | 1.2692 | **1.2578** |
| KO | 0.551 | −0.07 – 0.90 | −0.33 – 1.13 | 0.9562 | **0.9423** | 0.9435 |

RMSE is for one-step-ahead return prediction, in percent. The Kalman filter predicts best for three stocks and rolling OLS for two. JPM has by far the largest estimated beta variance ($\hat\sigma^2_\beta = 5.5\times10^{-2}$, against $1.1\times10^{-4}$ for MSFT), and its filtered beta swings beyond any plausible range. On that stock, a noisier state estimate costs prediction accuracy.

**Smoothing.** For AAPL, the RTS smoother reduces the mean standard error of beta from 0.282 to 0.199, a **29.4% reduction**. The estimated alpha variance collapses to about zero, so alpha is effectively constant.

### B. Simulation: why the beta edge shrinks

| Metric (20 reps × 5,000 days) | Static | Rolling | Kalman |
|---|---:|---:|---:|
| Beta-tracking RMSE | 1.189 | 0.421 | **0.235** |
| Return-prediction RMSE | 2.100 | 1.553 | **1.490** |
| Noise floor (true beta known) | 1.460 | 1.460 | 1.460 |
| Return RMSE above the floor | 0.640 | 0.093 | **0.030** |

The Kalman filter beats both benchmarks in **20 of 20 replications**. The 5.1× beta advantage over static OLS compresses to 1.41× in return RMSE: every method shares the 1.46 idiosyncratic floor, and Kalman sits only 0.03 above it. On real AAPL data the gain over static OLS falls further, to 0.7%.

**Window length.** In a second study (40 reps × 2,000 days), the MSE of rolling beta rises steadily with window length: 0.072 (63 days), 0.109 (126), 0.205 (252), 0.415 (504) and 0.659 (756). The MLE-tuned Kalman filter (0.057) beats every window, with no window to choose.

**Diebold–Mariano, real data (15 tests).** Kalman beats static OLS significantly for MSFT and XOM. Rolling beats static for MSFT, JPM and KO. **Kalman vs rolling is never significant.** In 10 of the 15 comparisons the forecasts are statistically indistinguishable.

### C. Model diagnostics

| | Simulated data | Real data (Ljung–Box p, lag 20) |
|---|---|---|
| Innovations | Mean 0.013, variance 1.000, excess kurtosis 0.014; Jarque–Bera p = 0.979, Ljung–Box p = 0.371 | White only for MSFT (p = 0.25); p < 0.01 for AAPL, JPM, XOM, KO |
| Squared innovations | — | p < 0.001 for all five stocks |

The filter is correctly implemented: on data drawn from its own model, the innovations are white and Gaussian. On real data, the squared innovations show strong conditional heteroskedasticity. The constant-variance assumption is the model's main misspecification, and it motivates the GARCH layer.

**Multivariate pooling.** The partial correlations of the five stocks' errors, from the precision matrix, are small: mean |ρ| 0.095, max 0.198. With little cross-sectional information, the multivariate filter offers only a modest gain over five univariate filters.

### D. Factor model and volatility

| Stock | CAPM R² | Fama–French R² | Size (SMB) | Value (HML) | FF alpha (% p.a.) |
|---|---:|---:|---:|---:|---:|
| AAPL | 0.431 | 0.459 | −0.205 | −0.395 | 14.88 |
| MSFT | 0.538 | 0.602 | −0.388 | −0.474 | 5.77 |
| JPM | 0.525 | 0.722 | −0.228 | 1.250 | 5.63 |
| XOM | 0.413 | 0.480 | −0.175 | 0.512 | 0.27 |
| KO | 0.319 | 0.351 | −0.300 | 0.095 | 3.23 |

Adding size and value raises R² for every stock. JPM gains the most (0.525 → 0.722) because of its strong value loading. All five load negatively on size, as expected for mega-caps.

- **Asymmetry matters.** Symmetric GARCH(1,1) has the worst AIC for all five stocks. TGARCH has the best AIC for four, and EGARCH (or APARCH) for XOM. The EGARCH leverage term is negative for all five (−0.051 to −0.092).
- **Best fit is not the best forecast.** The model with the lowest AIC differs from the model with the lowest out-of-sample forecast RMSE for four of five stocks.
- **VaR fails over the long run but passes recently.** Over 4,030 days, 99% VaR is breached on 1.64–2.08% of days, and the Kupiec test rejects for every stock. Over the last 500 days, 9 of 10 tests pass; the exception is JPM at 99%, with 11 breaches against 5 expected (p = 0.020).
- **Correlations rise in crises.** DCC-GARCH ($a = 0.027$, $b = 0.950$) gives an average pairwise correlation of 0.325 in calm periods and 0.443 in crises (Jun 2008–Jun 2009 and Feb–Jul 2020).
- **Stress replay.** An equal-weight portfolio of the five stocks (beta 0.99) returned −17.9% in Sep–Nov 2008 (market −30.1%), −36.5% in the COVID crash (market −33.6%) and −6.7% in Jan–Jun 2022 (market −20.6%).

### E. Hedge ratios (in-sample)

| Hedging effectiveness (% variance removed) | Static | Rolling | Kalman | DCC-GARCH |
|---|---:|---:|---:|---:|
| Average, 5 stocks, full sample | 46.6 | 48.8 | 53.9 | 47.4 |
| Average, calm periods | 38.7 | 41.0 | 44.6 | — |
| Average, crisis periods | 61.9 | 64.0 | 70.9 | — |

Hedging improves the annualised Sharpe ratio for **none of the five stocks**: it strips out the market premium along with the market risk. Mean returns in crisis periods do improve for all five. Kalman and DCC hedge ratios correlate at 0.76 on average.

> **Caveat.** These figures hedge day *t* with the filtered state $a_{t|t}$, which already contains day *t*'s return. The rolling window also includes day *t*, and the static beta uses the full sample. The project's own simulation exposes the bias: hedging with $a_{t|t}$ leaves a variance of 1.458, below the 1.726 left by the *true* hedge ratio. That is impossible for a genuine out-of-sample hedge. Treat the Kalman advantage in this table as an upper bound. The pairs-trading backtest below does not have this problem.

### F. Pairs trading

**Exploratory study (`pairs-trading.ipynb`).** Of 10 pairs among the five CAPM stocks, only AAPL–MSFT is cointegrated (Engle–Granger p = 0.0001; Johansen trace 46.5 against a 95% critical value of 15.5). XOM–CVX, KO–PEP and JPM–BAC are not. When the Kalman cointegrating coefficient was estimated by MLE, **the observation-noise variance collapsed to zero**. The filter then fitted the spread exactly and the backtest became meaningless: zero P&L from 358 trades. That failure shaped the walk-forward design, in which the noise variance is fixed from formation residuals and the filter speed comes from a small grid.

#### Walk-forward backtest (`pairs-trading-2.ipynb`), out of sample from Jan 2007 to Dec 2025

**Pair selection.** The 38 formation windows produced 165 pair-windows: 24 windows filled all 5 slots, and one window found a single pair. The selected set turns over constantly. There are 48 distinct pairs, and none is chosen in more than 7 of the 38 windows; the most frequent are C/PNC, JPM/PNC, AEP/ED and AEP/DUK. By sector, the 165 selections are banks 52, utilities 44, consumer staples 29, energy 22 and retail 18.

**Performance:**

| | Kalman (gross) | Kalman (net) | Static (gross) | Static (net) |
|---|---:|---:|---:|---:|
| Annual return | 0.44% | −0.18% | 0.06% | −1.73% |
| Annual volatility | 2.75% | 2.75% | 3.75% | 3.76% |
| Sharpe | 0.16 | **−0.06** | 0.02 | **−0.46** |
| Max drawdown | −9.57% | **−11.70%** | −22.72% | **−39.35%** |
| Trades | 254 | 254 | 731 | 731 |
| Hit rate | 55.1% | 55.1% | 40.4% | 40.4% |
| Avg holding (days) | 10.4 | 10.4 | 11.2 | 11.2 |

| Robustness check | Result |
|---|---|
| Cost sweep (net Sharpe) | 0 bps: 0.16 · 5 bps: 0.05 · 10 bps: −0.06 · 20 bps: −0.29. Break-even is about 7 bps per leg |
| Entry threshold (net Sharpe) | \|z\| > 1.5: −0.32 · \|z\| > 2.0: −0.06 · \|z\| > 2.5: −0.09 |
| Kalman − static Sharpe | +0.40, with a 95% block-bootstrap interval of [−0.11, 0.88] (21-day blocks, 1,000 resamples) |
| Kalman net Sharpe | −0.06, t-stat −0.28, 95% interval [−0.45, 0.34] |
| Random cross-sector pairs (placebo) | Net Sharpe 0.13 at 5.75% volatility; real pairs −0.06 at 2.75% |
| Market exposure | Beta to S&P 500 0.020 (t = 10.1), correlation 0.144, alpha −0.42% p.a. |
| Crisis years (Kalman net) | 2008: +0.79% · 2020: −3.50% · 2022: −3.11% |

**Year by year (net P&L, %, sum of daily returns):**

| Year | Kalman | Static | | Year | Kalman | Static |
|---|---:|---:|---|---|---:|---:|
| 2007 | 0.41 | 5.91 | | 2017 | −0.05 | −1.33 |
| 2008 | 0.79 | 2.91 | | 2018 | 1.90 | −3.00 |
| 2009 | −1.66 | −11.49 | | 2019 | 1.22 | −3.55 |
| 2010 | −0.35 | −6.03 | | 2020 | −3.50 | −5.25 |
| 2011 | 0.47 | −2.80 | | 2021 | −0.07 | 0.15 |
| 2012 | 0.79 | 3.67 | | 2022 | −3.11 | −1.20 |
| 2013 | 0.15 | −0.41 | | 2023 | −0.68 | −1.01 |
| 2014 | −5.20 | −5.35 | | 2024 | −0.09 | 2.63 |
| 2015 | 1.44 | −0.93 | | 2025 | 2.34 | −3.35 |
| 2016 | 1.84 | −2.34 | | | | |

The Kalman hedge is positive in 10 of 19 years against 5 for the static hedge, and does better than static in 13 of 19 years. Summed over all years, the net P&L is −3.4% for Kalman and −32.8% for static. The static hedge's worst year is 2009 (−11.5%). Kalman's worst year is 2014 (−5.2%), when both methods lost about the same.

**Interpretation.** The dynamic hedge is a better **risk control**. It trades 65% less, wins more often, has about a quarter less volatility, and cuts maximum drawdown by 70%. It is not a source of alpha: the net Sharpe is indistinguishable from zero, the improvement over the static hedge is not significant at 5%, and random pairs do no worse. On this data, the edge comes from managing risk, not from selecting pairs.

**Simulation check.** With a known, drifting cointegrating coefficient (20 reps), Kalman recovers it with RMSE 0.007, against 0.106 for static OLS and 0.130 for rolling OLS, and wins every replication.

## Limitations and Critical Evaluation

- **Look-ahead in the hedging comparison.** Section E hedges with same-day filtered states and full-sample parameters, and the simulation result (hedged variance below the perfect-hedge level) confirms the bias. These results should be rerun with the one-step-ahead state $a_{t|t-1}$ and a lagged rolling window before being read as out-of-sample.
- **Constant observation variance.** Real innovations fail whiteness tests for four of five stocks, and their squares fail for all five. A Kalman filter with GARCH or stochastic-volatility errors is the natural extension. Fat tails (excess kurtosis up to 7.8 in standardised residuals) also break the optimality of the Gaussian filter.
- **Contemporaneous regressor.** "Return prediction" conditions on the same-day market return. It measures how well each method explains returns given the market, not a tradable forecast.
- **MLE fragility.** Likelihood maximisation collapsed the noise variance in the exploratory pairs model, drove the alpha variance to about zero, and lets JPM's beta range from −0.64 to 5.36. Nelder–Mead without bounds or multiple starts offers no protection against such corners.
- **Survivorship bias.** The walk-forward universe consists of 25 stocks that still trade in 2025, chosen with hindsight.
- **Pairs strategy edge.** The net Sharpe is not significant, the placebo matches it, and the market beta, though small (0.02), is statistically non-zero.
- **VaR over long horizons.** The GJR-GARCH-t VaR under-covers at 99% over 16 years for every stock. The notebook's 95% Kupiec p-value returned NaN in the long-window test, so only the 99% result there is conclusive.
- **DCC estimate on its bound.** The DCC persistence parameter $b$ sits exactly on its upper bound of 0.95, so the true persistence may be higher.
- **Simulation calibration.** The simulated pair is calibrated from KO–PEP, which is not itself cointegrated, and the simulated series fails the Engle–Granger test (p = 0.95). The bias–variance tables in the notebooks average across replications whose true paths differ, so only their MSE column is valid. This README reports MSE only.
- **Small cross-section.** Five stocks, with AAPL and MSFT both in technology, limit how far the CAPM results generalise.