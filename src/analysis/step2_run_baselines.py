"""
STEP 2: Test the 4 simple buying habits on real prices, 2010 to Nov 2026.

Runs every habit for palm oil and crude oil, at 3 storage costs (10%, 20%, 30%
a year), and prints a comparison table.

How to run (from the project folder):
  python src/analysis/step2_run_baselines.py
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))   # so we can import procure.py
from procure import backtest, buy_every_month, buy_ahead, score

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)

habits = {
    "Buy every month": buy_every_month,
    "Buy 3 months ahead": buy_ahead(3),
    "Buy 6 months ahead": buy_ahead(6),
    "Buy 12 months ahead": buy_ahead(12),
}

rows = []
for commodity in ["palm_oil", "crude_oil"]:
    for storage in [0.10, 0.20, 0.30]:
        reference = backtest(prices[commodity], buy_every_month, storage)
        for name, habit in habits.items():
            result = backtest(prices[commodity], habit, storage)
            row = score(result, reference)
            row.update(commodity=commodity, storage_pct=int(storage * 100), habit=name)
            rows.append(row)

table = pd.DataFrame(rows)[["commodity", "storage_pct", "habit", "avg_cost",
                            "saving_vs_monthly_pct", "worst_5pct_month", "worst_12m_avg"]]
table = table.round(2)
table.to_csv("outputs/step2_baseline_results.csv", index=False)

pd.set_option("display.width", 200)
print(table.to_string(index=False))
print("\nSaved to outputs/step2_baseline_results.csv")
