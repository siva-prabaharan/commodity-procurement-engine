"""
STEP 6: Re-test the smart rule with REALISTIC TIMING.

Old timing (steps 4 and 5): decide with data up to February AND buy at
  February's price. Impossible in real life: February is over when its data is known.

New timing (the user's logic):
  - End of February: the model uses all data up to the end of February,
    forecasts, and the rule decides how many months of stock to buy.
  - In March: the company buys at March's price (unknown when deciding).
  - End of March: March's real price is added; decide again for April.

The rule compares each future month's expected price with the price it will
actually pay (March's, itself a forecast):
  expected gain of buying month j's stock in March
      = expected price in month j / expected price in March - 1
  buy it only if that gain beats j months of storage cost; stop at the first
  month that doesn't pay; at most 6 months of stock.

Everything else is unchanged: same forecasts, same caution formula, same 12
start months, same storage costs. Fixed habits (buy every month, 3/6/12 ahead)
use no forecasts, so timing does not change them.

Same tests as step 5, now under realistic timing:
  T1 Step 4 rule, palm oil, 10% storage: still beats buying monthly in at least 8 of 12 runs?
  T2 Caution 0.25, palm oil, 20% storage: still lower worst year than the step 4 rule
     with at most 0.5% extra cost in at least 8 of 12 runs?

How to run (from the project folder, after step 3b; replace procure.py first):
  python src/analysis/step6_realistic_timing.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from procure import backtest, buy_every_month, score

MAX_COVER = 6
WINNER_LONG = {"palm_oil": "seasonal", "crude_oil": "hist"}
START_MONTHS = pd.date_range("2010-01-01", "2010-12-01", freq="MS")
END = "2026-11-01"

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)
fc = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])


def forecast_changes(commodity, caution):
    """Expected % change from this month's price to 1..6 months later (step 4 / 4b forecasts)."""
    f = fc[fc["commodity"] == commodity]

    def pick(h, source):
        g = f[f["horizon"] == h].set_index("date")
        return g[f"{source}_q50"] + caution * (g[f"{source}_q90"] - g[f"{source}_q50"])

    t = pd.DataFrame({1: pick(1, "model_AC"),
                      3: pick(3, WINNER_LONG[commodity]),
                      6: pick(6, WINNER_LONG[commodity])})
    t[2] = (t[1] + t[3]) / 2
    t[4] = t[3] + (t[6] - t[3]) / 3
    t[5] = t[3] + 2 * (t[6] - t[3]) / 3
    t = np.exp(t[[1, 2, 3, 4, 5, 6]]) - 1
    return {d: row.values for d, row in t.iterrows()}


def actual_changes(commodity):
    """Real % change 1..6 months later (perfect-foresight yardstick only)."""
    p = prices[commodity]
    t = pd.DataFrame({h: p.shift(-h) / p - 1 for h in range(1, 7)})
    return {d: row.values for d, row in t.iterrows()}


def smart_rule(changes, storage_per_year, timing):
    """timing='old': buy at the decision month's price (steps 4-5).
       timing='new': decision at the end of the month, buy next month (realistic)."""
    per_month = storage_per_year / 12

    def policy(history, stock, month_number, total_months):
        row = changes.get(history.index[-1])     # forecasts made with data up to the last known month
        cover = 1
        if row is not None and not np.isnan(row).any():
            for j in range(1, MAX_COVER):
                if timing == "old":
                    gain = row[j - 1]                          # vs the decision month's price
                else:
                    gain = (1 + row[j]) / (1 + row[0]) - 1     # vs next month's (purchase month's) price
                if gain <= j * per_month:
                    break
                cover += 1
        cover = min(cover, total_months - month_number)
        return max(0.0, cover - stock)
    return policy


def run(commodity, policy_name, storage, start, timing):
    delay = 0 if timing == "old" else 1
    if policy_name == "Buy every month":
        policy = buy_every_month
    elif policy_name == "Step 4 rule":
        policy = smart_rule(CHANGES[commodity][0.0], storage, timing)
    elif policy_name == "Caution 0.25":
        policy = smart_rule(CHANGES[commodity][0.25], storage, timing)
    else:
        policy = smart_rule(CHANGES[commodity]["perfect"], storage, timing)
    return backtest(prices[commodity], policy, storage, start=start, end=END, decision_delay=delay)


CHANGES = {c: {0.0: forecast_changes(c, 0.0), 0.25: forecast_changes(c, 0.25),
               "perfect": actual_changes(c)} for c in ["palm_oil", "crude_oil"]}
STRATS = ["Step 4 rule", "Caution 0.25", "Perfect foresight"]

# ==== 1. Old vs new timing over the 12 start months ====================================
rows = []
for commodity in ["palm_oil", "crude_oil"]:
    for storage in [0.10, 0.20, 0.30]:
        for start in START_MONTHS:
            ref = run(commodity, "Buy every month", storage, start, "new")
            for timing in ["old", "new"]:
                for name in STRATS:
                    s = score(run(commodity, name, storage, start, timing), ref)
                    rows.append(dict(commodity=commodity, storage_pct=int(storage * 100),
                                     start=start.strftime("%b %Y"), timing=timing, strategy=name,
                                     avg_cost=s["avg_cost"], saving_pct=s["saving_vs_monthly_pct"],
                                     worst_year=s["worst_12m_avg"]))
runs = pd.DataFrame(rows)
runs.round(3).to_csv("outputs/step6_runs.csv", index=False)

summary = (runs.groupby(["commodity", "storage_pct", "strategy", "timing"], sort=False)
               .agg(wins_of_12=("saving_pct", lambda s: int((s > 0).sum())),
                    avg_saving_pct=("saving_pct", "mean"),
                    lowest_saving_pct=("saving_pct", "min"),
                    avg_worst_year=("worst_year", "mean"))
               .round(2).reset_index())
summary.to_csv("outputs/step6_summary.csv", index=False)
pd.set_option("display.width", 220)
print("1. OLD vs NEW TIMING: wins out of 12 start months vs buying every month, and saving %\n")
print(summary.to_string(index=False))

# ==== 2. Re-run the two tests under realistic timing =================================
new = runs[runs.timing == "new"]
g = new[(new.commodity == "palm_oil") & (new.storage_pct == 10) & (new.strategy == "Step 4 rule")]
t1 = int((g["saving_pct"] > 0).sum())
print(f"\n2. TESTS UNDER REALISTIC TIMING\n\n  T1 step 4 rule, palm oil, 10% storage beats monthly in {t1} of 12 runs "
      f"-> {'STILL ROBUST' if t1 >= 8 else 'NOT ROBUST any more'}")
p20 = new[(new.commodity == "palm_oil") & (new.storage_pct == 20)]
passes = 0
for start in p20["start"].unique():
    s = p20[p20.start == start].set_index("strategy")
    monthly_cost = s.loc["Step 4 rule", "avg_cost"] / (1 - s.loc["Step 4 rule", "saving_pct"] / 100)
    if (s.loc["Caution 0.25", "worst_year"] < s.loc["Step 4 rule", "worst_year"]
            and s.loc["Caution 0.25", "avg_cost"] <= monthly_cost * 1.005):
        passes += 1
print(f"  T2 caution 0.25, palm oil, 20% storage passes in {passes} of 12 runs "
      f"-> {'STILL KEPT' if passes >= 8 else 'DROPPED'}")

# ==== 3. Break-even under realistic timing ===========================================
print("\n3. BREAK-EVEN UNDER REALISTIC TIMING (saving vs monthly, averaged over 12 start months)\n")
be = []
for commodity in ["palm_oil", "crude_oil"]:
    refs = {s: run(commodity, "Buy every month", 0.0, s, "new")["total_cost"].mean() for s in START_MONTHS}
    for pct in range(0, 41):
        for name in ["Step 4 rule", "Caution 0.25"]:
            sav = [(1 - run(commodity, name, pct / 100, s, "new")["total_cost"].mean() / refs[s]) * 100
                   for s in START_MONTHS]
            be.append(dict(commodity=commodity, storage_pct=pct, rule=name, avg_saving_pct=round(np.mean(sav), 3)))
be = pd.DataFrame(be)
be.to_csv("outputs/step6_breakeven.csv", index=False)
wide = be.pivot_table(index="storage_pct", columns=["commodity", "rule"], values="avg_saving_pct")
print(wide[wide.index % 5 == 0].round(2).to_string())
print()
for (c, r), gg in be.groupby(["commodity", "rule"]):
    bad = gg[gg["avg_saving_pct"] <= 0]
    print(f"  {c:9s} {r:12s}: saving stops being positive at storage cost "
          f"{str(bad['storage_pct'].min()) + '%' if len(bad) else 'above 40%'}")
print("\nSaved: outputs/step6_runs.csv, step6_summary.csv, step6_breakeven.csv")
