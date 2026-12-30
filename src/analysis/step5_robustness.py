"""
STEP 5: Robustness checks. Are our results real, or just luck?

Check 1, different start months:
  Every earlier test started in January 2010. Here everything is run 12 times,
  starting in each month of 2010 (Jan, Feb, ... Dec), always ending in Nov 2026.
  Then we count in how many of the 12 runs each result holds.

Check 2, storage-cost break-even:
  The step 4 rule (and caution 0.25) at every storage cost from 0% to 40% in
  1% steps. Saving vs buying every month is averaged over the 12 start months.
  Break-even = the first storage cost at which the average saving is no longer
  positive.

Decisions fixed before running (approved Dec 16 and Dec 21, 2026):
  D1 Caution 0.25 for palm oil is KEPT only if, in at least 8 of 12 runs at 20%
     storage, its worst year is lower than the step 4 rule's AND its average cost
     is at most 0.5% above buying every month. Otherwise it is DROPPED.
  D2 The step 4 rule for palm oil at 10% storage is called ROBUST only if it
     beats buying every month in at least 8 of 12 runs.

The rules are the same as in steps 2, 4 and 4b (same forecasts, same logic).

How to run (from the project folder, after step 3b):
  python src/analysis/step5_robustness.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from procure import backtest, buy_every_month, buy_ahead, score

MAX_COVER = 6
WINNER_LONG = {"palm_oil": "seasonal", "crude_oil": "hist"}
START_MONTHS = pd.date_range("2010-01-01", "2010-12-01", freq="MS")
END = "2026-11-01"

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)
fc = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])


def decision_values(commodity, caution):
    """Same as step 4 (caution 0) and step 4b protection (caution > 0)."""
    f = fc[fc["commodity"] == commodity]

    def pick(h, source):
        g = f[f["horizon"] == h].set_index("date")
        middle, high = g[f"{source}_q50"], g[f"{source}_q90"]
        return middle + caution * (high - middle)

    t = pd.DataFrame({1: pick(1, "model_AC"),
                      3: pick(3, WINNER_LONG[commodity]),
                      6: pick(6, WINNER_LONG[commodity])})
    t[2] = (t[1] + t[3]) / 2
    t[4] = t[3] + (t[6] - t[3]) / 3
    t[5] = t[3] + 2 * (t[6] - t[3]) / 3
    t = np.exp(t[[1, 2, 3, 4, 5, 6]]) - 1
    return {d: row.values for d, row in t.iterrows()}   # fast lookup: date -> 6 values


def smart_rule(values, storage_per_year):
    """The step 4 rule, unchanged."""
    per_month = storage_per_year / 12

    def policy(history, stock, month_number, total_months):
        row = values.get(history.index[-1])
        cover = 1
        if row is not None:
            for j in range(1, MAX_COVER):
                if np.isnan(row[j - 1]) or row[j - 1] <= j * per_month:
                    break
                cover += 1
        cover = min(cover, total_months - month_number)
        return max(0.0, cover - stock)
    return policy


# ==== CHECK 1: 12 start months =========================================================
rows = []
for commodity in ["palm_oil", "crude_oil"]:
    values = {0.0: decision_values(commodity, 0.0), 0.25: decision_values(commodity, 0.25)}
    for storage in [0.10, 0.20, 0.30]:
        strategies = {
            "Buy every month": buy_every_month,
            "Buy 3 months ahead": buy_ahead(3),
            "Buy 6 months ahead": buy_ahead(6),
            "Buy 12 months ahead": buy_ahead(12),
            "Step 4 rule": smart_rule(values[0.0], storage),
            "Caution 0.25": smart_rule(values[0.25], storage),
        }
        for start in START_MONTHS:
            ref = backtest(prices[commodity], buy_every_month, storage, start=start, end=END)
            for name, policy in strategies.items():
                res = backtest(prices[commodity], policy, storage, start=start, end=END)
                s = score(res, ref)
                rows.append(dict(commodity=commodity, storage_pct=int(storage * 100),
                                 start=start.strftime("%b %Y"), strategy=name,
                                 avg_cost=s["avg_cost"], saving_pct=s["saving_vs_monthly_pct"],
                                 worst_year=s["worst_12m_avg"]))
runs = pd.DataFrame(rows)
runs.round(3).to_csv("outputs/step5_start_months.csv", index=False)

pd.set_option("display.width", 220)
print("CHECK 1: IN HOW MANY OF THE 12 START MONTHS DID EACH STRATEGY BEAT BUYING EVERY MONTH?")
print("(numbers show: wins out of 12 | lowest / average / highest saving %)\n")
summary = []
for (c, st, name), g in runs[runs.strategy != "Buy every month"].groupby(
        ["commodity", "storage_pct", "strategy"], sort=False):
    summary.append(dict(commodity=c, storage_pct=st, strategy=name,
                        wins_of_12=int((g["saving_pct"] > 0).sum()),
                        lowest_saving_pct=round(g["saving_pct"].min(), 2),
                        avg_saving_pct=round(g["saving_pct"].mean(), 2),
                        highest_saving_pct=round(g["saving_pct"].max(), 2)))
summary = pd.DataFrame(summary)
summary.to_csv("outputs/step5_summary.csv", index=False)
print(summary.to_string(index=False))

# ---- Decision D1: caution 0.25 for palm oil -----------------------------------------
p20 = runs[(runs.commodity == "palm_oil") & (runs.storage_pct == 20)]
d1 = []
for start in p20["start"].unique():
    g = p20[p20.start == start].set_index("strategy")
    lower_worst = g.loc["Caution 0.25", "worst_year"] < g.loc["Step 4 rule", "worst_year"]
    cheap_enough = g.loc["Caution 0.25", "avg_cost"] <= g.loc["Buy every month", "avg_cost"] * 1.005
    d1.append(dict(start=start,
                   step4_worst_year=round(g.loc["Step 4 rule", "worst_year"], 1),
                   caution_worst_year=round(g.loc["Caution 0.25", "worst_year"], 1),
                   caution_extra_cost_pct=round(-g.loc["Caution 0.25", "saving_pct"], 2),
                   passes=("yes" if (lower_worst and cheap_enough) else "no")))
d1 = pd.DataFrame(d1)
n1 = (d1["passes"] == "yes").sum()
print("\nDECISION D1: caution 0.25 for palm oil (20% storage), run by run\n")
print(d1.to_string(index=False))
print(f"\n  -> passes in {n1} of 12 runs: caution 0.25 is {'KEPT (optional insurance mode)' if n1 >= 8 else 'DROPPED'}")

# ---- Decision D2: step 4 rule for palm oil at 10% storage ---------------------------
g = runs[(runs.commodity == "palm_oil") & (runs.storage_pct == 10) & (runs.strategy == "Step 4 rule")]
n2 = int((g["saving_pct"] > 0).sum())
print(f"\nDECISION D2: step 4 rule, palm oil, 10% storage beats buying monthly in {n2} of 12 runs "
      f"-> {'ROBUST' if n2 >= 8 else 'NOT ROBUST'}")

# ==== CHECK 2: storage-cost break-even =================================================
print("\nCHECK 2: STORAGE-COST BREAK-EVEN (saving vs buying monthly, averaged over the 12 start months)\n")
be_rows = []
for commodity in ["palm_oil", "crude_oil"]:
    values = {0.0: decision_values(commodity, 0.0), 0.25: decision_values(commodity, 0.25)}
    refs = {s: backtest(prices[commodity], buy_every_month, 0.0, start=s, end=END)["total_cost"].mean()
            for s in START_MONTHS}   # buying monthly never stores stock, so storage cost doesn't matter
    for pct in range(0, 41):
        storage = pct / 100
        for caution in [0.0, 0.25]:
            savings = []
            for s in START_MONTHS:
                cost = backtest(prices[commodity], smart_rule(values[caution], storage), storage,
                                start=s, end=END)["total_cost"].mean()
                savings.append((1 - cost / refs[s]) * 100)
            be_rows.append(dict(commodity=commodity, storage_pct=pct,
                                rule=("Step 4 rule" if caution == 0 else "Caution 0.25"),
                                avg_saving_pct=round(np.mean(savings), 3)))
be = pd.DataFrame(be_rows)
be.to_csv("outputs/step5_breakeven.csv", index=False)
wide = be.pivot_table(index="storage_pct", columns=["commodity", "rule"], values="avg_saving_pct")
print(wide[wide.index % 5 == 0].round(2).to_string())
print()
for (c, r), g in be.groupby(["commodity", "rule"]):
    not_positive = g[g["avg_saving_pct"] <= 0]
    point = f"{not_positive['storage_pct'].min()}%" if len(not_positive) else "above 40%"
    print(f"  {c:9s} {r:12s}: saving stops being positive at storage cost {point}")

print("\nSaved: outputs/step5_start_months.csv, step5_summary.csv, step5_breakeven.csv")
