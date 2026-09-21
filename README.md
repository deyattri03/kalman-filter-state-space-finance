# kalman-filter-state-space-finance
volatility-modelling-capm-hedge-ratio-estimation-pairs-trading-analysis

# Kalman Filter & State-Space Methods in Finance

Time-varying betas, hedge ratios and cointegration on five US stocks — estimated with the Kalman filter, and checked against what the standard static and rolling-window approaches would have told you instead.

---

## What this project is about

Most of applied finance quietly assumes that key relationships hold still. A stock's sensitivity to the market, the hedge ratio between an asset and its index, the equilibrium tying two related stocks together — all of these get treated as fixed numbers you estimate once and reuse.

They aren't fixed. I wanted to know whether estimating them dynamically — letting them drift day to day — actually improves the decisions that depend on them, and, just as importantly, where it doesn't.

The short version: the relationships genuinely move, and the Kalman filter tracks that movement far better than a static estimate. But whether that better tracking shows up in the outcomes you care about depends entirely on which outcome you look at — and for daily return prediction, it mostly doesn't. Working out why took most of the effort here.

Everything runs on the same five stocks (AAPL, MSFT, JPM, XOM, KO) and the S&P 500, daily from 2006 to 2026, pulled from Yahoo Finance.

---

## Why bother making beta time-varying

The classic CAPM gives each stock one beta for its whole history. Run a rolling regression instead and you can watch that beta move — AAPL's swings between roughly 0.4 and 1.6 over the sample, and it moves most violently around 2008 and 2020, exactly when getting risk right matters most.

So the constant-beta assumption isn't a harmless simplification. It's wrong in a way that bites hardest during crises. The whole project starts from there.

I implemented the filters and smoothers from scratch in NumPy rather than calling a library, with the hyperparameters estimated by maximum likelihood through the prediction-error decomposition. That was partly so I understood every line of it, and partly because it's the difference between "I ran a package" and "I can tell you what happens inside it."

---

## The three applications

The same idea — a drifting parameter as a hidden state — runs through three problems.

**Dynamic CAPM.** Time-varying market beta, estimated univariate and then jointly across all five stocks with a correlated vector error. Filtered and smoothed estimates, each with uncertainty bands.

**Dynamic hedging.** The hedge ratio for shorting the index against a stock is just its beta, so the same estimates become a hedging tool. I compare static, rolling, Kalman and DCC-GARCH hedge ratios by how much portfolio variance and tail risk each one removes.

**Pairs trading.** Here the drifting parameter is the cointegrating coefficient between two related stocks. Track it with the filter, build a spread, trade the z-score, and see whether a better-estimated coefficient makes for a better strategy.

---

## How I checked whether any of it actually works

This is the part I care about most, because it's where a project like this usually cheats without meaning to.

**The problem with real data.** You can never see the true beta — it's a hidden quantity, and no exchange publishes it. So on real data you can only compare return prediction, which turns out to be the wrong test.

**So I ran a simulation study.** I generated data where I set the true beta myself, then handed it to the three methods without telling them the answer, and measured how closely each recovered the truth. That is the only setting where estimation accuracy can be compared directly. The Kalman filter wins there by a wide margin — several times more accurate than the static estimate.

**Then I tested significance properly.** Diebold-Mariano tests, with HAC standard errors, on the return forecasts — because a gap of 1.45 versus 1.46 means nothing until you know whether it survives sampling noise. Mostly it doesn't, and that is a real finding rather than an embarrassment.

**And I decomposed the error.** A bias-variance breakdown showing that static estimation is bias-dominated (it can't move), rolling is variance-dominated (it's noisy), and the filter sits between them — resolving the same trade-off by maximum likelihood instead of by an arbitrary window length.

---

## What I found

**The methods look almost identical on return prediction — and that's the point, not a failure.** Idiosyncratic noise makes up somewhere between half and two-thirds of daily return variance. That's a floor every method shares, and no beta estimate, however good, can predict tomorrow's company-specific news. So the return errors cluster together, Diebold-Mariano can't separate them, and if the Kalman filter had won big here I'd have suspected a bug. The real advantage lives in estimation accuracy — visible only in simulation — and in risk measurement, not in daily forecasting.

**The filter's edge is structural, not a lucky tuning.** Static, rolling and Kalman all face the same bias-variance trade-off. The rolling window trades bias for variance according to a window length you have to pick with no principled rule. The filter picks its equivalent by maximum likelihood, and throws in uncertainty bands and a likelihood for model comparison for free.

**Hedging is insurance, not a free lunch.** Dynamic hedging cuts variance and tail risk — Value-at-Risk and Expected Shortfall both improve — and stress tests show hedged portfolios come through 2008 and 2020 with far smaller losses. But over this bull-market sample it lowers risk-adjusted returns, because it strips out profitable market exposure along with the risk. Its value is conditional: it shows up in crises, not in the unconditional Sharpe ratio.

**The multivariate model helped less than I expected — and I can show why.** The precision matrix, which is the inverse of the error covariance, shows the stocks' errors are almost conditionally independent once you control for the others. With no shared information to pool, the joint filter can't do much more than five separate ones would. A more correlated cross-section would change that.

---

## Where the assumptions break

Worth being honest about, because the diagnostics don't fully cooperate.

**The Gaussian assumption fails in the tails.** QQ-plots and Jarque-Bera tests show clear excess kurtosis — returns are fat-tailed, and the Kalman filter is only optimal under normality. That's a genuine limitation, and it's why the volatility models use Student-t errors and why heavy-tailed or particle-filter extensions are the natural next step.

**Constant error variance is a simplification the data pushes back on.** The CAPM assumes a fixed error covariance, but the squared-innovation autocorrelation shows volatility clustering it can't capture — which is exactly what the GARCH and DCC work is there to handle. The two halves of the project each patch the other's blind spot.

**The bull-market period colours the hedging story.** The unfavourable Sharpe result is partly an artefact of 2006–2026 trending upward. A sample with sustained drawdowns would tilt the trade-off back toward hedging.

So the honest takeaway isn't "the Kalman filter wins." It's a map of where dynamic estimation helps, which metrics can even detect the improvement, and which assumptions quietly limit the whole thing.

---

## Supporting work

Alongside the three main applications:

- **Volatility.** A full GARCH family — GARCH, GJR, TGARCH, APARCH, EGARCH — selected by AIC and BIC, plus DCC-GARCH for time-varying correlations, out-of-sample volatility forecasts, and Value-at-Risk backtested with the Kupiec test.
- **Cointegration.** Both the Engle-Granger and Johansen tests, with half-life and Hurst-exponent diagnostics for the speed of mean reversion.
- **Risk.** Value-at-Risk and Expected Shortfall computed across the volatility, hedging and pairs work, plus historical and hypothetical stress tests.
- **Factor model.** A Fama-French three-factor extension, moving from a single market factor to market, size and value.

---

## Files in this repo
