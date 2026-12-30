"""
STEP 4: The smart buying rule, tested on real prices from Jan 2010 to Nov 2026.

The rule (approved):
  Each month, buy a future month's stock NOW only if its price is expected to
  rise by more than it costs to store it until then. Stop at the first future
  month where it does not pay. Never hold more than 6 months of stock.

  storage cost of holding a unit j months  = j x (storage per year / 12)
  expected price rise j months ahead       = from the forecasts (middle case)

Forecasts used (the winners locked in step 3c):
  1 month ahead    : ML model A+C (both commodities)
  3 and 6 months   : seasonal history (palm oil), plain history (crude oil)
  2, 4, 5 months   : in between the neighbouring forecasts

Perfect-foresight yardstick:
  The same rule, but fed the ACTUAL future prices instead of forecasts.
  Impossible in real life; it shows the most this rule could have saved.

Pass test (fixed before running):
  The smart rule passes for a commodity if, at 20% storage cost, its average
  cost is lower than buying every month.

How to run (from the project folder, after step 3b):
  python src/analysis/step4_smart_rule.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from procure import backtest, buy_every_month, buy_ahead, score

MAX_COVER = 6
BEST_LONG = {"palm_oil": "seasonal", "crude_oil": "hist"}   # winners for 3 and 6 months

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)
fc = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])


def expected_changes(commodity):
    """For every month: expected % change 1..6 months ahead (middle case), as a table."""
    f = fc[fc["commodity"] == commodity]
    m1 = f[f["horizon"] == 1].set_index("date")["model_AC_q50"]
    m3 = f[f["horizon"] == 3].set_index("date")[f"{BEST_LONG[commodity]}_q50"]
    m6 = f[f["horizon"] == 6].set_index("date")[f"{BEST_LONG[commodity]}_q50"]
    t = pd.DataFrame({1: m1, 3: m3, 6: m6})
    t[2] = (t[1] + t[3]) / 2                     # in between 1 and 3
    t[4] = t[3] + (t[6] - t[3]) / 3              # in between 3 and 6
    t[5] = t[3] + 2 * (t[6] - t[3]) / 3
    return np.exp(t[[1, 2, 3, 4, 5, 6]]) - 1     # log change -> % change


def actual_changes(commodity):
    """The real future % change 1..6 months ahead (only for the yardstick)."""
    p = prices[commodity]
    return pd.DataFrame({j: p.shift(-j) / p - 1 for j in range(1, 7)})


def smart_rule(changes, storage_per_year, log=None):
    """Build a buying policy from a table of expected changes.
    If `log` is a list, the chosen cover (months of stock wanted) is appended each month."""
    per_month = storage_per_year / 12

    def policy(history, stock, month_number, total_months):
        date = history.index[-1]
        cover = 1                                     # always cover this month
        if date in changes.index:
            row = changes.loc[date]
            for j in range(1, MAX_COVER):             # future months 1..5
                gain = row[j]
                if pd.isna(gain) or gain <= j * per_month:
                    break                             # first month that doesn't pay: stop
                cover += 1
        cover = min(cover, total_months - month_number)   # don't buy past the test end
        if log is not None:
            log.append(cover)
        return max(0.0, cover - stock)
    return policy


rows, ahead_rows = [], []
for commodity in ["palm_oil", "crude_oil"]:
    forecast_changes = expected_changes(commodity)
    perfect_changes = actual_changes(commodity)
    for storage in [0.10, 0.20, 0.30]:
        reference = backtest(prices[commodity], buy_every_month, storage)
        strategies = {
            "Buy every month": buy_every_month,
            "Buy 3 months ahead": buy_ahead(3),
            "Buy 6 months ahead": buy_ahead(6),
            "Buy 12 months ahead": buy_ahead(12),
            "SMART RULE": smart_rule(forecast_changes, storage, smart_log := []),
            "Perfect foresight (yardstick)": smart_rule(perfect_changes, storage, perfect_log := []),
        }
        results = {}
        for name, policy in strategies.items():
            res = backtest(prices[commodity], policy, storage)
            results[name] = res
            row = score(res, reference)
            row.update(commodity=commodity, storage_pct=int(storage * 100), strategy=name)
            rows.append(row)

        monthly = results["Buy every month"]["total_cost"].mean()
        smart = results["SMART RULE"]["total_cost"].mean()
        perfect = results["Perfect foresight (yardstick)"]["total_cost"].mean()
        captured = (monthly - smart) / (monthly - perfect) * 100 if monthly > perfect else np.nan
        ahead_rows.append(dict(commodity=commodity, storage_pct=int(storage * 100),
                               max_possible_saving_pct=round((1 - perfect / monthly) * 100, 2),
                               smart_saving_pct=round((1 - smart / monthly) * 100, 2),
                               share_of_max_captured_pct=round(captured, 1),
                               smart_months_wanting_extra_stock=sum(c > 1 for c in smart_log),
                               perfect_months_wanting_extra_stock=sum(c > 1 for c in perfect_log),
                               test_months=len(smart_log)))

table = pd.DataFrame(rows)[["commodity", "storage_pct", "strategy", "avg_cost",
                            "saving_vs_monthly_pct", "worst_5pct_month", "worst_12m_avg"]].round(2)
yard = pd.DataFrame(ahead_rows)
table.to_csv("outputs/step4_results.csv", index=False)
yard.to_csv("outputs/step4_yardstick.csv", index=False)

pd.set_option("display.width", 200)
print("ALL STRATEGIES\n")
print(table.to_string(index=False))
print("\nPERFECT-FORESIGHT YARDSTICK\n")
print(yard.to_string(index=False))
print("\nPASS TEST (20% storage: smart rule cheaper than buying every month?)")
for c in ["palm_oil", "crude_oil"]:
    s = table[(table.commodity == c) & (table.storage_pct == 20)].set_index("strategy")["avg_cost"]
    print(f"  {c}: smart {s['SMART RULE']:.2f} vs monthly {s['Buy every month']:.2f} -> "
          f"{'PASS' if s['SMART RULE'] < s['Buy every month'] else 'FAIL'}")
print("\nSaved: outputs/step4_results.csv and outputs/step4_yardstick.csv")
