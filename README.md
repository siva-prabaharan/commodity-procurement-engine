# Commodity Procurement Timing Engine

**When should a manufacturer buy volatile raw materials, and how much stock should it hold?**

This project forecasts palm oil and crude oil prices as a range (machine learning plus price history), turns the forecast into a buying decision with a transparent cost-benefit rule, and backtests everything on real monthly prices from 2010 to 2026.

**Live dashboard:** [commodity-procurement-timing-engine.streamlit.app](https://commodity-procurement-timing-engine.streamlit.app)

![Dashboard](docs/dashboard.png)

---

## The problem

Palm oil (soaps, detergents, shampoos) and crude oil (plastics, packaging) are core inputs for consumer-goods companies, and both swing hard: palm oil more than doubled in the 12 months to March 2008, and fell 55% from its March 2022 peak by October 2023. Every month a procurement team decides whether to buy only this month's need or to stock up ahead of a price rise. Stocking up is not free: holding stock costs storage, insurance, spoilage and the money tied up in it (the *carrying cost*).

## How it works

```
Monthly prices ──► Forecast (low / middle / high) ──► Buying rule ──► Recommendation
 (World Bank,        next month: ML model              buy a future      "Buy 5 months
  1960-2026)         3 and 6 months: price history     month now only    of stock"
                                                       if its expected
                                                       rise beats the
                                                       cost of storing it
```

1. **Forecast** a low, middle and high case (10th, 50th and 90th percentiles) for 1, 3 and 6 months ahead:
   - **Next month: machine learning.** A gradient-boosting model (scikit-learn, quantile loss) learns from 14 price signals: recent changes over 1 to 12 months, price vs its 12- and 36-month average, recent volatility, the other commodity's changes, the gap to soybean oil (a substitute), and the calendar month. It is trained on every month since 1980 and retrained monthly. Its range is then widened by the size of its own past misses (calibration), so that about 8 in 10 outcomes land inside.
   - **3 and 6 months: price history**, which was more accurate than ML at these horizons in testing. Take every past 3-month (or 6-month) price change since 1980, sort them, and read off the 10th, 50th and 90th percentiles; apply them to today's price. For palm oil, only changes that started in the same calendar month are used, because palm oil has harvest seasons; crude oil uses all months.
   - *Example:* palm oil was $1,086 in November 2026. Past November-to-February changes give a low case of −9.3%, a middle of +4.3% and a high of +13.2%, so the 3-month forecast is $985 / $1,133 / $1,229.
   - Months 2, 4 and 5 ahead are filled in between the 1, 3 and 6-month forecasts.
2. **Decide.** For each future month, buy its stock now only if the expected price rise beats the cost of storing it until then. Stop at the first month that doesn't pay; hold at most 6 months.
3. **Test honestly.** Walk-forward backtest, retrained every month, deciding with last month's data and buying at this month's price. Every pass test was fixed before running.

## Key results

Backtest 2010 to Nov 2026, realistic timing, averaged over 12 different start months. Savings are compared with buying every month.

| Strategy | Palm oil, 10% carrying cost | Crude oil, 10% carrying cost |
| --- | --- | --- |
| Fixed habits (buy 3, 6 or 12 months ahead) | −0.7% to −3.6%, never reliably better | −0.7% to −3.9% |
| **Smart rule (this project)** | **+0.72%, better in 12 of 12 start months** | about 0% (no harm) |
| Perfect foresight (the ceiling) | +6.75% | +8.38% |

- **Break-even:** the rule saves money for palm oil when carrying cost is below about **14% a year**; above that, buying every month is better.
- **Recent period (2024 to 2026):** palm oil +0.68%, crude oil +2.36% at 10% carrying cost.
- **Forecasting:** the ML model beat the best history benchmark only at 1 month ahead (2 to 3% lower pinball loss); at 3 and 6 months simple history won. Knowing where ML doesn't help is part of the result.
- **News signal (tested, not used):** news attention from GDELT (11 years, Google BigQuery) captured real events, such as Indonesia's 2022 palm oil export ban and the 2023 OPEC+ cut, but did not pass the pre-set forecasting test and did not improve savings. Reported as future work.
- **Live tool = tested strategy:** the dashboard engine reproduces all 70 backtest decisions from January 2024 to November 2026.

## Dashboard

- Choose the commodity, the carrying cost and the stock already held; the recommendation updates instantly.
- A month strip shows which months this purchase covers; the chart shows the price history and the 6-month forecast range.
- **Add next month's prices:** *Try it* shows a what-if without saving (anyone); *Save* adds the month permanently (admin password) and the model retrains. Saving commits the new row to this repository through a token kept in Streamlit Secrets, never in the code.

## Repository map

Folders match the three groups: `src/` holds the final tool and the shared engine, `src/analysis/` the work behind the results, `src/experiments/` what was tested and not adopted.

**1. The final tool**

| Path | What it does |
| --- | --- |
| `dashboard.py` | Streamlit dashboard (live link above) |
| `src/final_recommendation.py` | Final engine: next month's recommendation, plus the 70/70 pass test |
| `src/step1_prepare_data.py` | Cleans the World Bank Pink Sheet into `data/prices_monthly.csv` and checks for gaps |

**2. The analysis behind the results** (in the order it was done)

| Path | What it does |
| --- | --- |
| `src/procure.py` | Shared backtest engine (used by the analysis and experiment scripts): monthly stock, oldest-first use, carrying cost, scoring |
| `src/analysis/step2_run_baselines.py` | Four fixed buying habits (monthly, 3, 6, 12 months ahead) |
| `src/analysis/step3_forecast.py` | First forecasts, retrained yearly (the ML model was overconfident) |
| `src/analysis/step3b_forecast_v2.py` | Monthly walk-forward: history benchmarks, ML with more data and calibration |
| `src/analysis/step3c_compare_all.py` | All ML variants compared; best forecaster per commodity and horizon |
| `src/analysis/step4_smart_rule.py` | The buying rule and the perfect-foresight yardstick |
| `src/analysis/step5_robustness.py` | 12 start months and the carrying-cost break-even |
| `src/analysis/step6_realistic_timing.py` | Re-test with realistic timing (decide last month, buy this month) |
| `src/analysis/step6b_forecast_source_check.py` | Mix of ML and history vs history only vs ML only |

**3. Tested but not adopted**

| Path | What was tested | Outcome |
| --- | --- | --- |
| `src/experiments/step4b_protection.py` | A cautious rule that leans toward the high-price case | Passed 0 of 12 start-month tests under realistic timing |
| `src/experiments/step7_news_signals.py`, `sql/` | News attention from GDELT, 2015 to 2026 (BigQuery SQL) | Worked as a signal (it caught the 2022 export ban and the 2023 OPEC+ cut); feeds the test below |
| `src/experiments/step7b_news_ml_test.py`, `src/experiments/step7c_news_savings_check.py` | News signals inside the ML model | Missed the pre-set forecasting test and did not improve savings |

## How to run

```bash
pip install -r requirements.txt
python src/final_recommendation.py --test    # pass test: 70 of 70 decisions match the backtest
python src/final_recommendation.py           # recommendation in the terminal
streamlit run dashboard.py                   # dashboard at localhost:8501
```

Each step script can be run on its own from the project folder (for example `python src/analysis/step6_realistic_timing.py`).

**Monthly update:** add the new month on the dashboard (*Save*), or add one line to `data/prices_monthly.csv` (`date,palm_oil,crude_oil,soybean_oil`). The model retrains on the new data automatically.

## Data

- **Prices:** World Bank Commodity Price Data (Pink Sheet), monthly averages in US$, January 1960 to November 2026. Soybean oil is used as a model input because it substitutes for palm oil.
- **News:** GDELT Global Knowledge Graph via the Google BigQuery free sandbox.

## Limitations

- Monthly average prices, not the prices of specific contracts; fixed monthly demand.
- The carrying cost differs by company, so results are shown across 0 to 40% with a break-even.
- The rule uses the middle forecast only; forecasts are often too optimistic, which is why savings disappear above about 14% carrying cost.
- New months are entered by hand: the World Bank data has no stable download address.
- No futures prices or hedging, which a real procurement desk would use.

## Built with

Python, pandas, scikit-learn, Plotly, Streamlit, SQL (Google BigQuery), Git and GitHub, Streamlit Community Cloud.

---

Sivasubramanian, NIT Trichy · [GitHub](https://github.com/siva-prabaharan)
