"""
STEP 6b: Quick check. Which forecast source gives the smart rule the best results?

Three versions of the forecasts the rule uses (1, 3 and 6 months ahead;
2, 4 and 5 months filled in between, as before):

  Mix (current) : 1 month = ML model A+C ; 3 and 6 months = history
  All ML        : 1, 3 and 6 months = ML model A+C
  All history   : 1, 3 and 6 months = history
  (history = seasonal history for palm oil, plain history for crude oil)

Everything else is unchanged: realistic timing (decide at the end of the month,
buy next month), the same smart rule, 12 start months, storage 10/20/30%.

Part 1 prints forecast ACCURACY of each source (pinball loss, from step 3b).
Part 2 prints the SAVINGS of the smart rule with each version.

Rule fixed before running: keep the Mix unless another version has a higher
average saving AND beats the Mix in at least 8 of 12 start months at 10% storage.

How to run (from the project folder, after steps 3b and 6):
  python src/analysis/step6b_forecast_source_check.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from procure import backtest, buy_every_month

MAX_COVER = 6
HISTORY = {"palm_oil": "seasonal", "crude_oil": "hist"}
START_MONTHS = pd.date_range("2010-01-01", "2010-12-01", freq="MS")
END = "2026-11-01"

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)
fc = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])
scores = pd.read_csv("outputs/step3b_scores.csv")


def versions(commodity):
    h = HISTORY[commodity]
    return {"Mix (current)": {1: "model_AC", 3: h, 6: h},
            "All ML": {1: "model_AC", 3: "model_AC", 6: "model_AC"},
            "All history": {1: h, 3: h, 6: h}}


def forecast_changes(commodity, sources):
    f = fc[fc["commodity"] == commodity]
    t = pd.DataFrame({hz: f[f["horizon"] == hz].set_index("date")[f"{src}_q50"]
                      for hz, src in sources.items()})
    t[2] = (t[1] + t[3]) / 2
    t[4] = t[3] + (t[6] - t[3]) / 3
    t[5] = t[3] + 2 * (t[6] - t[3]) / 3
    t = np.exp(t[[1, 2, 3, 4, 5, 6]]) - 1
    return {d: row.values for d, row in t.iterrows()}


def smart_rule(changes, storage_per_year):
    """The step 6 rule (realistic timing): compare each future month with the purchase month."""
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


pd.set_option("display.width", 200)

# ---- Part 1: accuracy -------------------------------------------------------------
print("PART 1: FORECAST ACCURACY (pinball loss, lower is better; test 2010 to Nov 2026, from step 3b)\n")
acc = []
for c in ["palm_oil", "crude_oil"]:
    for name, src in versions(c).items():
        row = dict(commodity=c, version=name)
        for hz in [1, 3, 6]:
            s = scores[(scores.commodity == c) & (scores.horizon == hz) & (scores.forecaster == src[hz])]
            row[f"{hz}m_loss"] = float(s["pinball_loss"].iloc[0])
        row["total_loss"] = round(row["1m_loss"] + row["3m_loss"] + row["6m_loss"], 3)
        acc.append(row)
print(pd.DataFrame(acc).to_string(index=False))

# ---- Part 2: savings --------------------------------------------------------------
rows = []
for c in ["palm_oil", "crude_oil"]:
    changes = {name: forecast_changes(c, src) for name, src in versions(c).items()}
    for storage in [0.10, 0.20, 0.30]:
        for start in START_MONTHS:
            ref = backtest(prices[c], buy_every_month, storage, start=start, end=END,
                           decision_delay=1)["total_cost"].mean()
            for name, ch in changes.items():
                cost = backtest(prices[c], smart_rule(ch, storage), storage, start=start, end=END,
                                decision_delay=1)["total_cost"].mean()
                rows.append(dict(commodity=c, storage_pct=int(storage * 100), start=start.strftime("%b %Y"),
                                 version=name, saving_pct=(1 - cost / ref) * 100))
runs = pd.DataFrame(rows)
runs.round(3).to_csv("outputs/step6b_runs.csv", index=False)

summary = (runs.groupby(["commodity", "storage_pct", "version"], sort=False)["saving_pct"]
               .agg(wins_vs_monthly_of_12=lambda s: int((s > 0).sum()),
                    avg_saving_pct="mean", lowest_pct="min", highest_pct="max")
               .round(2).reset_index())
summary.to_csv("outputs/step6b_summary.csv", index=False)
print("\nPART 2: SMART RULE SAVINGS vs BUYING EVERY MONTH (realistic timing, 12 start months)\n")
print(summary.to_string(index=False))

# ---- Decision ---------------------------------------------------------------------
print("\nDECISION (10% storage): does another version beat the Mix?\n")
for c in ["palm_oil", "crude_oil"]:
    g = runs[(runs.commodity == c) & (runs.storage_pct == 10)].pivot(index="start", columns="version",
                                                                       values="saving_pct")
    keep = "Mix (current)"
    for other in ["All ML", "All history"]:
        wins = int((g[other] > g["Mix (current)"]).sum())
        better_avg = g[other].mean() > g["Mix (current)"].mean()
        verdict = "BEATS the Mix" if (better_avg and wins >= 8) else "does not beat the Mix"
        print(f"  {c:9s} {other:12s}: avg {g[other].mean():+.2f}% vs Mix {g['Mix (current)'].mean():+.2f}%, "
              f"better in {wins} of 12 start months -> {verdict}")
print("\nSaved: outputs/step6b_runs.csv, step6b_summary.csv")
