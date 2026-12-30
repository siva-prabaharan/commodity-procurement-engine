"""
STEP 4b: Combined forecast + protection ("a cautious buyer").

Upgrade 1, combined forecast:
  A month is "jumpy" if the price's swing over the last 12 months (standard
  deviation of monthly changes) is above its 75th percentile, using only months
  known so far (from 1980). In jumpy months the 3- and 6-month forecasts come
  from the ML model A+C (which widens its range); in calm months from the locked
  winners (seasonal history for palm oil, plain history for crude oil).
  The 1-month forecast is always the ML model A+C.

Upgrade 2, protection (caution dial, applied every month):
  value used for the decision = middle + caution x (high - middle)
  caution 0 = the step 4 rule; tested at 0.25 and 0.5.

The buying rule itself is unchanged from step 4: buy a future month's stock now
only if the value above beats the storage cost of holding it until then; stop at
the first month that doesn't pay; at most 6 months of stock.

Pass test (fixed before running), at 20% storage, for each commodity:
  (1) worst year lower than the step 4 rule's, AND
  (2) average cost at most 0.5% above buying every month.

How to run (from the project folder, after step 3b):
  python src/experiments/step4b_protection.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from procure import backtest, buy_every_month, score

MAX_COVER = 6
WINNER_LONG = {"palm_oil": "seasonal", "crude_oil": "hist"}

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)
fc = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])


def jumpy_months(commodity):
    """True for months whose 12-month swing is above its 75th percentile so far."""
    swing = np.log(prices[commodity]).diff().rolling(12).std()
    swing = swing[swing.index >= "1980-01-01"]
    threshold = swing.expanding().quantile(0.75)        # uses only months up to each date
    return swing > threshold


def decision_values(commodity, combined, caution):
    """Expected % change 1..6 months ahead that the rule will compare with storage cost."""
    f = fc[fc["commodity"] == commodity]
    jumpy = jumpy_months(commodity)

    def pick(h, source):
        g = f[f["horizon"] == h].set_index("date")
        middle, high = g[f"{source}_q50"], g[f"{source}_q90"]
        return middle + caution * (high - middle)          # the caution dial

    v1 = pick(1, "model_AC")
    v3_win, v6_win = pick(3, WINNER_LONG[commodity]), pick(6, WINNER_LONG[commodity])
    if combined:
        v3_ml, v6_ml = pick(3, "model_AC"), pick(6, "model_AC")
        is_jumpy = jumpy.reindex(v3_win.index).fillna(False).astype(bool)
        v3 = v3_ml.where(is_jumpy, v3_win)
        v6 = v6_ml.where(is_jumpy, v6_win)
    else:
        v3, v6 = v3_win, v6_win
    t = pd.DataFrame({1: v1, 3: v3, 6: v6})
    t[2] = (t[1] + t[3]) / 2
    t[4] = t[3] + (t[6] - t[3]) / 3
    t[5] = t[3] + 2 * (t[6] - t[3]) / 3
    return np.exp(t[[1, 2, 3, 4, 5, 6]]) - 1


def actual_changes(commodity):
    p = prices[commodity]
    return pd.DataFrame({j: p.shift(-j) / p - 1 for j in range(1, 7)})


def smart_rule(changes, storage_per_year, log):
    """The step 4 rule, unchanged."""
    per_month = storage_per_year / 12

    def policy(history, stock, month_number, total_months):
        date = history.index[-1]
        cover = 1
        if date in changes.index:
            row = changes.loc[date]
            for j in range(1, MAX_COVER):
                if pd.isna(row[j]) or row[j] <= j * per_month:
                    break
                cover += 1
        cover = min(cover, total_months - month_number)
        log.append(cover)
        return max(0.0, cover - stock)
    return policy


VERSIONS = [  # (name, combined forecast?, caution)
    ("Step 4 rule (reference)", False, 0.0),
    ("Combined only", True, 0.0),
    ("Protection 0.25", False, 0.25),
    ("Protection 0.5", False, 0.5),
    ("Combined + protection 0.25", True, 0.25),
    ("Combined + protection 0.5", True, 0.5),
]

rows = []
for commodity in ["palm_oil", "crude_oil"]:
    j = jumpy_months(commodity)
    share = j["2010":"2026-11"].mean() * 100
    print(f"{commodity}: {share:.0f}% of test months were 'jumpy'")
    for storage in [0.10, 0.20, 0.30]:
        reference = backtest(prices[commodity], buy_every_month, storage)
        runs = [("Buy every month", buy_every_month, None)]
        for name, combined, caution in VERSIONS:
            log = []
            runs.append((name, smart_rule(decision_values(commodity, combined, caution), storage, log), log))
        log = []
        runs.append(("Perfect foresight (yardstick)", smart_rule(actual_changes(commodity), storage, log), log))
        for name, policy, log in runs:
            res = backtest(prices[commodity], policy, storage)
            row = score(res, reference)
            row.update(commodity=commodity, storage_pct=int(storage * 100), strategy=name,
                       months_wanting_extra_stock=(sum(c > 1 for c in log) if log is not None else 0))
            rows.append(row)

table = pd.DataFrame(rows)[["commodity", "storage_pct", "strategy", "avg_cost", "saving_vs_monthly_pct",
                            "worst_5pct_month", "worst_12m_avg", "months_wanting_extra_stock"]].round(2)
table.to_csv("outputs/step4b_results.csv", index=False)
pd.set_option("display.width", 220)
print("\nALL STRATEGIES\n")
print(table.to_string(index=False))

print("\nPASS TEST at 20% storage: worst year below the step 4 rule AND avg cost at most 0.5% above monthly\n")
for c in ["palm_oil", "crude_oil"]:
    t = table[(table.commodity == c) & (table.storage_pct == 20)].set_index("strategy")
    ref_worst = t.loc["Step 4 rule (reference)", "worst_12m_avg"]
    monthly = t.loc["Buy every month", "avg_cost"]
    for name, _, _ in VERSIONS[1:]:
        r = t.loc[name]
        ok = r["worst_12m_avg"] < ref_worst and r["avg_cost"] <= monthly * 1.005
        print(f"  {c:9s} {name:28s} worst year {r['worst_12m_avg']:8.2f} (step 4: {ref_worst:.2f}), "
              f"avg {r['avg_cost']:7.2f} (limit {monthly * 1.005:.2f}) -> {'PASS' if ok else 'fail'}")
print("\nSaved: outputs/step4b_results.csv")
