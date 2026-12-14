# Methodology

This note explains each step in plain terms and points to the function that does it, so the numbers can be traced from raw data to finding. Results are generated into `findings.md` on each run; this file describes the method only.

## 1. Conventions

- **Quotation.** Every series is stored as local currency units per 1 USD (for example IDR 15,500 per USD). A rise means the dollar strengthened. `cleaning.normalise_quotes` inverts any series configured as `usd_per_local`.
- **Currency value.** The value of a currency is `V = 1 / rate`, the dollars one local unit buys. Returns are taken on `V`, so a negative return means the local currency weakened. This keeps "dollar strength" and "local weakness" the same sign across every table and chart.
- **Log returns.** `r_t = ln(V_t / V_{t-1})`. Logs add across days, which is what the decomposition in section 6 needs. Percent changes are converted back with `exp(sum) - 1`.
- **Nominal amounts across currencies are never compared.** IDR 155 million and SGD 13 million are not comparable numbers. Cross-market comparisons use percentages only, and local-currency columns are suffixed `_lcu`.

## 2. Data and cleaning (`data.py`, `cleaning.py`)

- **Source.** The Frankfurter API v2. The ECB provider supplies IDR, MYR, PHP, SGD and THB. The ECB does not publish the dong, so VND comes from the Monetary Authority of Singapore provider. If the primary provider returns nothing for a currency, a configured fallback (the API's blended feed) is used and recorded in the quality table.
- **Why two providers matter.** ECB rates are one snapshot a day (about 14:15 CET). MAS rates are Singapore end-of-day. Two series struck at different times of day are partly responding to different news, so same-date correlations that involve VND are biased downward. This is disclosed as a limitation rather than corrected, and section 3 describes a check that shows how large the effect is.
- **Cache.** Downloads are split by calendar year and saved as CSV in `data/raw`, with a manifest of every request. A year that has ended is final and is never re-downloaded unless `--refresh` is used. The current year expires after 24 hours. If a download fails after retries with exponential backoff, a stale cache is used and a warning is logged. `--offline` uses the cache only and stops with a clear error if a year is missing.
- **Seed rows.** The API returns the last observation before the requested start. Cleaning clips it so the sample starts exactly at the configured date.
- **Holidays and weekends.** Providers do not publish on their own holidays, so series have different gaps. Weekends are dropped. The default calendar rule `intersection` keeps only weekdays on which all six currencies have an observation, so no value is ever invented. The alternative `union_ffill` carries values forward up to `max_ffill_days`, which creates zero-return days and is not the default for that reason.
- **Validation.** Zero, negative or non-finite rates are removed. One-day moves larger than 5% are flagged in the quality table and kept, because genuine currency crises produce large moves and deleting them would flatter the data.
- **Quality table.** For each currency: source used, first and last date, raw and final observation counts, days dropped by calendar alignment, longest gap, and number of flagged moves.

## 3. Descriptive statistics (`analysis.py`)

- **Indexed performance.** `V_t / V_0 * 100`. Below 100 means weaker than on the first day.
- **Rolling volatility.** Standard deviation of daily log returns over 30 observations, times `sqrt(252)`, in percent. Annualizing by `sqrt(252)` assumes returns are roughly uncorrelated day to day.
- **Correlation matrix.** Pearson correlation of daily log returns. Returns, not levels, are used because levels trend and give spurious correlations.
- **Horizon check.** Correlations are also computed on non-overlapping 5-observation returns (configurable). Timing differences between sources shrink at longer horizons, so a gap between the daily and 5-day correlation of a currency, especially VND, shows how much of its low daily correlation may be a timing artifact. The check shows the size of the gap; it does not prove the cause.
- **Maximum drawdown.** The largest fall of `V` from a previous running peak, `min(V_t / max(V_s, s<=t) - 1)`, with peak date, trough date and recovery date.

## 4. Regional benchmark and leave-one-out regression

- **Benchmark.** The regional factor is the weighted average of the six log returns, equal weights by default and configurable. Its cumulative sum is the log of a geometric-weighted basket, so it is transparent and reproducible.
- **Why leave-one-out.** If a currency is regressed on a benchmark that contains itself, part of the "regional" movement is the currency's own movement, which inflates R-squared. For each currency `i`, the factor is therefore built from the other five, with weights renormalized: `F_{-i,t} = sum_{j != i} w_j r_{j,t} / sum_{j != i} w_j`.
- **Model.** `r_{i,t} = alpha_i + beta_i * F_{-i,t} + e_{i,t}`, fitted by ordinary least squares with an intercept, implemented directly in numpy.
- **Reading the output.** `beta` is how much the currency moves when its neighbors move by 1%. R-squared is the share of daily variance associated with the regional factor, so `1 - R-squared` is the country-specific share. The country-specific volatility is the standard deviation of the residuals, annualized.
- **Standard errors.** Newey-West (heteroskedasticity and autocorrelation consistent) with a Bartlett kernel and `floor(4 * (n/100)^(2/9))` lags. Financial returns have volatility clusters, which makes ordinary standard errors too small. With zero lags the estimator reduces to White's HC0, which is how it is tested.
- **Known bias.** The regressor is an average of noisy currencies, so it measures the true regional factor with error. This errors-in-variables problem biases betas toward zero, more so with few currencies. A test in the suite confirms the effect on synthetic data. Treat betas as lower bounds on regional sensitivity.

## 5. Country-specific episodes

- **Robust z-score.** `z = (e - median(e)) / (1.4826 * MAD(e))`, where MAD is the median absolute deviation. The constant 1.4826 makes the scale equal the standard deviation for normal data. Median and MAD are used instead of the mean and standard deviation because a few extreme days would otherwise inflate the scale and hide themselves.
- **Flagging.** A day is flagged when `|z| >= 4`. Flagged days less than 7 calendar days apart form one episode, summarized by start, end, peak day, peak `|z|` and cumulative residual move.
- **What it does not do.** It says a day was unusual relative to the region. It does not say why, and the report never states a cause. Events are only mentioned where a stress window is configured with a cited source.

## 6. Stress windows

- **Windows.** Four episodes are configured with start and end dates and cited sources. The sources describe the episodes; the exact boundaries are the analyst's choice and are labelled that way in `config.yaml`.
- **Per currency.** Total move over the window, the part associated with the regional factor, and the remainder. In logs, `total = beta * sum(F_{-i}) + country-specific`, exactly. In percent the components compound rather than add, so the report shows each converted separately. Betas are full-sample, so the regional part is "what the full-sample relationship would imply", not a window-specific estimate.
- **Per window.** Average move across currencies, mean pairwise correlation compared with the full-sample mean, and average annualized volatility. Correlation needs at least 10 days and windows below 5 days are skipped with a warning.
- **Caution.** With four windows and a few dozen observations each, differences are descriptive, not statistical tests.

## 7. Procurement exposure (`exposure.py`)

- **Assumptions.** Each market owes USD 10,000,000 a year in 12 equal installments of USD 833,333, paid on the first observed business day of each month. Local cost of an installment is `USD amount * rate` on the payment date.
- **Budget.** The budget rate for a year is the first observed rate of that calendar year. A year that starts mid-sample (not in January) has no valid beginning-of-year budget and is excluded from deviation statistics.
- **Deviation.** `deviation = rate_paid / budget_rate - 1`. Because the USD amount is fixed, this equals the percent change in local-currency cost. Positive means the dollar strengthened since the budget was set. By construction a January installment has zero deviation.
- **Budget uncertainty.** Ranked by the standard deviation of monthly deviations per market, alongside mean absolute deviation, 95th percentile absolute deviation, worst overrun and underrun, and the worst full-year variance (actual versus budgeted total local cost).
- **Scenarios.** Hypothetical. Each shock multiplies the latest observed rate by `1 + shock` and compares it with the latest year's budget rate, so the scenario deviation combines drift already accrued this year with the shock. The historical share of installments at or above the shock size, and the worst historical overrun, are reported beside it as separate columns so observation and hypothesis are never mixed.
- **Not modelled.** Hedging, forward points, revenue in local currency, price pass-through, cash timing within the month, taxes and transaction costs.

## 8. Coding decisions worth knowing

- **One config, no hidden constants.** Dates, providers, weights, thresholds, payment rules and stress windows all live in `config.yaml` and are validated on load with clear errors.
- **Pure functions for analysis.** `analysis.py` and `exposure.py` take DataFrames and return DataFrames with no file or network access, which is what makes them testable on synthetic data.
- **Network isolated in one module.** `data.py` is the only code that talks to the API. A fake session in the tests exercises retries, failures, empty responses and cache behavior without a network.
- **Generated report.** `report.py` builds `findings.md` and the README block from the computed tables, so text can never disagree with the numbers. Fixed text only describes method and caveats.
- **No statsmodels.** The regression and HAC covariance are about 40 lines of numpy, tested against scipy and against exact cases, which keeps the dependency list short and the method inspectable.
