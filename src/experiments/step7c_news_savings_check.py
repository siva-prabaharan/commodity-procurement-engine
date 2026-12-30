"""
STEP 7c (exploratory): Would the news forecasts have SAVED more money?

News failed the forecasting pass test in step 7b (coverage missed by one month),
so by the agreed rule it is NOT adopted. This check is for information only:
it shows whether news would have helped the buying decisions.

Candidates (the 6 numbers the smart rule needs come from 1, 3 and 6-month forecasts):
  Mix             : ML A+C at 1 month, history at 3 and 6 months   (step 3b forecasts)
  All history     : history at 1, 3 and 6 months                   (step 3b forecasts)
  ML + News-L     : ML A+C with link news at 1, 3 and 6 months     (step 7b forecasts)
  ML + News-H     : ML A+C with headline news at 1, 3 and 6 months (step 7b forecasts)
  ML (no news)    : ML A+C at 1, 3 and 6 months, same procedure as the news versions
History = seasonal history for palm oil, plain history for crude oil.

Same smart rule and realistic timing as steps 6 and 6b. Test months Jan 2024 -
Nov 2026; 12 start months (Jan to Dec 2024); carrying cost 10%, 20%, 30%.

How to run (from the project folder, after steps 3b and 7b):
  python src/experiments/step7c_news_savings_check.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from procure import backtest, buy_every_month

MAX_COVER = 6
HISTORY = {"palm_oil": "seasonal", "crude_oil": "hist"}
START_MONTHS = pd.date_range("2024-01-01", "2024-12-01", freq="MS")
END = "2026-11-01"

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)
f3b = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])
f7b = pd.read_csv("outputs/step7b_forecasts.csv", parse_dates=["date"])


def table_from(sources, commodity):
    """sources: {horizon: (dataframe_name, column_or_version)} -> date -> 6 expected % changes."""
    cols = {}
    for hz, (src, name) in sources.items():
        if src == "3b":
            g = f3b[(f3b.commodity == commodity) & (f3b.horizon == hz)].set_index("date")
            cols[hz] = g[f"{name}_q50"]
        else:
            g = f7b[(f7b.commodity == commodity) & (f7b.horizon == hz) & (f7b.version == name)].set_index("date")
            cols[hz] = g["q50"]
    t = pd.DataFrame(cols)
    t[2] = (t[1] + t[3]) / 2
    t[4] = t[3] + (t[6] - t[3]) / 3
    t[5] = t[3] + 2 * (t[6] - t[3]) / 3
    t = np.exp(t[[1, 2, 3, 4, 5, 6]]) - 1
    return {d: row.values for d, row in t.iterrows()}


def candidates(commodity):
    h = HISTORY[commodity]
    return {
        "Mix": {1: ("3b", "model_AC"), 3: ("3b", h), 6: ("3b", h)},
        "All history": {1: ("3b", h), 3: ("3b", h), 6: ("3b", h)},
        "ML (no news)": {hz: ("7b", "ML (no news)") for hz in [1, 3, 6]},
        "ML + News-H": {hz: ("7b", "ML + News-H") for hz in [1, 3, 6]},
        "ML + News-L": {hz: ("7b", "ML + News-L") for hz in [1, 3, 6]},
    }


def smart_rule(changes, storage_per_year):
    per_month = storage_per_year / 12

    def policy(history, stock, month_number, total_months):
        row = changes.get(history.index[-1])
        cover = 1
        if row is not None and not np.isnan(row).any():
            for j in range(1, MAX_COVER):
                if (1 + row[j]) / (1 + row[0]) - 1 <= j * per_month:
                    break
                cover += 1
        cover = min(cover, total_months - month_number)
        return max(0.0, cover - stock)
    return policy


rows = []
for c in ["palm_oil", "crude_oil"]:
    tables = {name: table_from(src, c) for name, src in candidates(c).items()}
    for storage in [0.10, 0.20, 0.30]:
        for start in START_MONTHS:
            ref = backtest(prices[c], buy_every_month, storage, start=start, end=END,
                           decision_delay=1)["total_cost"].mean()
            for name, t in tables.items():
                cost = backtest(prices[c], smart_rule(t, storage), storage, start=start, end=END,
                                decision_delay=1)["total_cost"].mean()
                rows.append(dict(commodity=c, storage_pct=int(storage * 100), start=start.strftime("%b %Y"),
                                 candidate=name, saving_pct=(1 - cost / ref) * 100))
runs = pd.DataFrame(rows)
runs.round(3).to_csv("outputs/step7c_runs.csv", index=False)
summary = (runs.groupby(["commodity", "storage_pct", "candidate"], sort=False)["saving_pct"]
               .agg(wins_vs_monthly_of_12=lambda s: int((s > 0).sum()), avg_saving_pct="mean",
                    lowest_pct="min", highest_pct="max").round(2).reset_index())
summary.to_csv("outputs/step7c_summary.csv", index=False)
pd.set_option("display.width", 200)
print("EXPLORATORY: SMART RULE SAVINGS vs BUYING EVERY MONTH, Jan 2024 - Nov 2026, 12 start months\n")
print(summary.to_string(index=False))
print("\nSaved: outputs/step7c_runs.csv, outputs/step7c_summary.csv")
