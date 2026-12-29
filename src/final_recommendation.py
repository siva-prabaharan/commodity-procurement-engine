"""
FINAL: What should we buy next month?

Uses the final strategy chosen on Dec 28, 2026 ("Mix" + smart rule):
  - 1 month ahead : ML model A+C (gradient boosting, data from 1980, calibrated range)
  - 3 and 6 months: history (seasonal history for palm oil, plain history for crude oil)
  - Smart rule with realistic timing: decide with data up to the latest month,
    buy in the NEXT month. For each future month, buy its stock now only if the
    expected price rise (vs the purchase month) beats the cost of storing it
    until then. Stop at the first month that doesn't pay. Max 6 months of stock.

Built in two parts so the dashboard can reuse it:
  make_forecasts(prices)                         slow, run once (a few seconds)
  recommend(forecast, carrying_cost, stock_held) instant, run on every change

Monthly updates: add the new month's row to data/prices_monthly.csv (or re-run
step 1 with the new World Bank file). Everything retrains on the latest data:
the ML model, the history pool, and the calibration (past misses after the
step 3b file are re-made here automatically).

How to run (from the project folder):
  python src/final_recommendation.py           recommendation + type other carrying costs
  python src/final_recommendation.py --test    pass test: must match the backtest's
                                               decisions in every month, Jan 2024 - Nov 2026
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent          # the project folder
PRICES_FILE = ROOT / "data" / "prices_monthly.csv"
STEP3B_FILE = ROOT / "outputs" / "step3b_forecasts.csv"
DATA_START = "1980-01-01"
QUANTILES = [0.10, 0.50, 0.90]
COMMODITIES = ["palm_oil", "crude_oil"]
HISTORY = {"palm_oil": "seasonal", "crude_oil": "hist"}       # final Mix choice
NAMES = {"palm_oil": "Palm oil", "crude_oil": "Crude oil"}
UNITS = {"palm_oil": ("US$", "tonne"), "crude_oil": ("US$", "barrel")}
MAX_COVER = 6           # never hold more than 6 months of stock (smart rule)
MIN_PAST_MISSES = 24    # calibration needs at least 24 past misses


def load_prices(path=PRICES_FILE):
    return pd.read_csv(path, index_col="date", parse_dates=True).sort_index()


# ==== Part 1: forecasts (slow, run once) ==============================================
def make_features(logp, commodity):
    """The same 14 signals as steps 3 and 3b."""
    p = logp[commodity]
    monthly_change = p.diff()
    f = pd.DataFrame(index=p.index)
    for k in [1, 3, 6, 12]:
        f[f"change_{k}m"] = p - p.shift(k)
    f["vs_avg_12m"] = p - p.rolling(12).mean()
    f["vs_avg_36m"] = p - p.rolling(36).mean()
    f["swing_6m"] = monthly_change.rolling(6).std()
    f["swing_12m"] = monthly_change.rolling(12).std()
    other = "crude_oil" if commodity == "palm_oil" else "palm_oil"
    f["other_change_3m"] = logp[other] - logp[other].shift(3)
    f["other_change_12m"] = logp[other] - logp[other].shift(12)
    f["vs_soybean"] = p - logp["soybean_oil"]
    f["soybean_change_3m"] = logp["soybean_oil"] - logp["soybean_oil"].shift(3)
    f["month"] = f.index.month
    return f


def _history_quantiles(logp, commodity, h, date):
    """History forecast: quantiles of all past h-month changes known by `date`."""
    y = logp[commodity].shift(-h) - logp[commodity]
    last_known = date - pd.DateOffset(months=h)
    known = y.index[(y.index >= DATA_START) & (y.index <= last_known)
                    & make_features(logp, commodity).notna().all(axis=1) & y.notna()]
    yk = y.loc[known].values
    if HISTORY[commodity] == "seasonal":
        yk = yk[known.month == date.month]          # only changes that started in this calendar month
    return np.quantile(yk, QUANTILES)


def _ml_quantiles(logp, commodity, date):
    """ML model (option C) 1-month forecast, trained on every outcome known by `date`."""
    X = make_features(logp, commodity)
    y = logp[commodity].shift(-1) - logp[commodity]
    last_known = date - pd.DateOffset(months=1)
    known = X.index[(X.index >= DATA_START) & (X.index <= last_known)
                    & X.notna().all(axis=1) & y.notna()]
    preds = []
    for q in QUANTILES:
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                                          max_leaf_nodes=8, min_samples_leaf=20, random_state=0)
        m.fit(X.loc[known], y.loc[known].values)
        preds.append(m.predict(X.loc[[date]])[0])
    return np.sort(preds)


def _calibration_shift(logp, commodity, date):
    """Option A: widen the ML range by the size of its own past misses.
    Past ML forecasts come from the step 3b file; months after that file ends
    are re-made here, so the calibration keeps learning as new months arrive."""
    actual = logp[commodity].shift(-1) - logp[commodity]          # what really happened next month
    f = pd.read_csv(STEP3B_FILE, parse_dates=["date"])
    g = f[(f.commodity == commodity) & (f.horizon == 1)].set_index("date")[["model_C_q10", "model_C_q90"]]
    last_needed = date - pd.DateOffset(months=1)                  # outcomes known by `date`
    extra = [m for m in pd.date_range(g.index.max() + pd.DateOffset(months=1), last_needed, freq="MS")
             if m in logp.index]
    for m in extra:                                               # re-make the missing past forecasts
        q = _ml_quantiles(logp, commodity, m)
        g.loc[m] = [q[0], q[2]]
    g = g.sort_index()
    a = actual.reindex(g.index)
    miss = np.maximum(g["model_C_q10"] - a, a - g["model_C_q90"])
    past = miss[miss.index <= last_needed].dropna().values
    if len(past) < MIN_PAST_MISSES:
        return 0.0
    return float(np.quantile(past, min(1.0, 0.8 * (1 + 1 / len(past)))))


def make_forecasts(prices=None, as_of=None, commodities=COMMODITIES, calibrate=True):
    """Forecasts for each commodity, made with data up to `as_of` (default: latest month).
    Returns {commodity: {"date", "price", "q": {horizon: (q10, q50, q90) as log changes}}}."""
    prices = load_prices() if prices is None else prices
    logp = np.log(prices)
    out = {}
    for c in commodities:
        date = pd.Timestamp(as_of) if as_of is not None else logp[c].dropna().index[-1]
        ml = _ml_quantiles(logp, c, date)
        if calibrate:
            s = _calibration_shift(logp, c, date)
            ml = np.array([ml[0] - s, ml[1], ml[2] + s])
        out[c] = {"date": date, "price": float(prices.loc[date, c]),
                  "q": {1: ml, 3: _history_quantiles(logp, c, 3, date), 6: _history_quantiles(logp, c, 6, date)}}
    return out


# ==== Part 2: the decision (instant, run on every change) =============================
def fill_months(a1, a3, a6):
    """Values for 1-6 months ahead from the 1, 3 and 6-month ones (months 2, 4, 5 in between)."""
    return np.array([a1, (a1 + a3) / 2, a3, a3 + (a6 - a3) / 3, a3 + 2 * (a6 - a3) / 3, a6])


def expected_changes(fc):
    """The 6 expected % changes (1-6 months ahead) the smart rule needs, from the middle cases."""
    return np.exp(fill_months(*(fc["q"][h][1] for h in (1, 3, 6)))) - 1


def recommend(fc, carrying_cost=0.10, stock_held=0.0):
    """Smart rule for the next purchase. carrying_cost per year (0.10 = 10%), stock_held in months."""
    ch = expected_changes(fc)
    per_month = carrying_cost / 12
    buy_price = fc["price"] * (1 + ch[0])            # expected price in the purchase month
    rows, cover = [], 1
    for j in range(1, MAX_COVER):
        rise = (1 + ch[j]) / (1 + ch[0]) - 1          # future month's price vs purchase month
        storage = j * per_month                       # cost of storing that month's stock j months
        worth = rise > storage
        rows.append(dict(month_ahead=j, expected_price=fc["price"] * (1 + ch[j]), expected_rise=rise,
                         storage_cost=storage, buy_now=worth, net_saving_per_unit=(rise - storage) * buy_price))
        if not worth:
            break
        cover += 1
    buy = max(0.0, cover - stock_held)
    buy = min(buy, 12 - stock_held)                   # same limits as the backtest engine
    if stock_held + buy < 1:
        buy = 1 - stock_held
    bought = [r for r in rows if r["buy_now"]]
    return dict(cover=cover, buy=buy, buy_price=buy_price, table=rows,
                expected_saving=sum(r["net_saving_per_unit"] for r in bought))


# ==== Printing =========================================================================
def report(c, fc, carrying_cost, stock_held):
    r = recommend(fc, carrying_cost, stock_held)
    d = fc["date"]
    cur, unit = UNITS[c]
    buy_month = (d + pd.DateOffset(months=1)).strftime("%b %Y")
    p = fc["price"]
    lines = [f"\n{NAMES[c].upper()} - purchase in {buy_month} (data up to {d:%b %Y}, carrying cost "
             f"{carrying_cost * 100:g}% a year, stock held {stock_held:g} months)",
             f"\n  Price forecast ({cur} per {unit})",
             f"    Latest price ({d:%b %Y}): {p:>12,.1f}"]
    for h, label in [(1, "1 month ahead "), (3, "3 months ahead"), (6, "6 months ahead")]:
        lo, mid, hi = (p * np.exp(v) for v in fc["q"][h])
        lines.append(f"    {label}:  low {lo:>9,.1f}   middle {mid:>9,.1f}   high {hi:>9,.1f}")
    lines.append(f"\n  Buy-ahead check (vs the purchase month's expected price of {r['buy_price']:,.1f})")
    lines.append("    Month   Expected rise   Storage cost   Net per unit   Buy now?")
    for t in r["table"]:
        lines.append(f"     +{t['month_ahead']}       {t['expected_rise'] * 100:+6.2f}%        "
                     f"{t['storage_cost'] * 100:5.2f}%      {t['net_saving_per_unit']:+8.2f}     "
                     f"{'YES' if t['buy_now'] else 'NO -> stop'}")
    extra = r["cover"] - 1
    if extra == 0:
        lines.append(f"\n  RECOMMENDATION: buy {r['buy']:g} month(s) of stock - just {buy_month}'s need, no buying ahead.")
        lines.append("  (Next month's expected rise does not cover its storage cost.)")
    else:
        lines.append(f"\n  RECOMMENDATION: hold {r['cover']} months of stock -> buy {r['buy']:g} month(s) now "
                     f"({buy_month}'s need + {extra} month(s) ahead).")
        lines.append(f"  Expected saving from buying ahead: about {r['expected_saving']:,.2f} {cur} per {unit}"
                     f" of monthly need.")
    print("\n".join(lines))


# ==== Pass test ========================================================================
def pass_test():
    """Fixed BEFORE running: for every purchase month Jan 2024 - Nov 2026, the months of stock
    this script targets (carrying cost 10%) must equal the step 7c backtest's (Mix). Any mismatch = bug."""
    from joblib import Parallel, delayed
    prices = load_prices()
    f = pd.read_csv(STEP3B_FILE, parse_dates=["date"])
    origins = pd.date_range("2023-12-01", "2026-10-01", freq="MS")   # decide here, buy next month

    def backtest_cover(c, date):          # exactly the step 7c smart rule on step 3b forecasts
        g = f[(f.commodity == c) & (f.date == date)].set_index("horizon")
        h = HISTORY[c]
        row = np.exp(fill_months(g.loc[1, "model_AC_q50"], g.loc[3, f"{h}_q50"], g.loc[6, f"{h}_q50"])) - 1
        cover = 1
        for j in range(1, MAX_COVER):
            if (1 + row[j]) / (1 + row[0]) - 1 <= j * 0.10 / 12:
                break
            cover += 1
        return cover

    def one(c, date):
        fc = make_forecasts(prices, date, [c], calibrate=False)[c]
        return dict(commodity=c, buy_month=(date + pd.DateOffset(months=1)).strftime("%b %Y"),
                    script=recommend(fc, 0.10, 0.0)["cover"], backtest=backtest_cover(c, date))

    print(f"Checking {len(origins) * 2} purchase months (retrains the ML each month; under a minute)...")
    res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(c, d) for c in COMMODITIES for d in origins))
    res["match"] = res.script == res.backtest
    for c in COMMODITIES:
        g = res[res.commodity == c]
        print(f"  {NAMES[c].upper():9s}: {g.match.sum()} of {len(g)} months match; months bought ahead: "
              f"script {int((g.script > 1).sum())}, backtest {int((g.backtest > 1).sum())}")
    bad = res[~res.match]
    if len(bad):
        print("\nMISMATCHES:\n" + bad.to_string(index=False))
    print(f"\nPASS TEST: {'PASSED' if bad.empty else 'FAILED'} ({res.match.sum()} of {len(res)} months match)")
    res.to_csv(ROOT / "outputs" / "final_pass_test.csv", index=False)
    print("Saved: outputs/final_pass_test.csv")


# ==== Main ============================================================================
if __name__ == "__main__":
    if "--test" in sys.argv:
        pass_test()
        sys.exit()
    print("Making forecasts (trains the ML model on all data, a few seconds)...")
    forecasts = make_forecasts()
    cost, stock = 0.10, 0.0
    while True:
        for c in COMMODITIES:
            report(c, forecasts[c], cost, stock)
        answer = input("\nType a carrying cost % and optionally stock held in months (e.g. '20' or '20 1'),"
                       " or press Enter to quit: ").split()
        if not answer:
            break
        try:
            cost = float(answer[0]) / 100
            stock = float(answer[1]) if len(answer) > 1 else 0.0
        except ValueError:
            print("Please type numbers, e.g. 15 or 15 2")
