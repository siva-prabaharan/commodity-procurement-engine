"""
STEP 3b: Improved forecasts, version 2.

Changes from step 3 (version 1):
  1. Everything is updated EVERY MONTH, not once a year. Each month, each
     forecaster uses every result known by that month.
  2. All forecasters learn from data starting in 1980, not 2000 (Option C).
  3. Three history benchmarks instead of one:
       - hist      : all past changes, every year counts equally
       - seasonal  : only past changes that started in the same calendar month
       - weighted  : all past changes, recent years count more (half-life 5 years)
  4. Two ML versions:
       - model_C   : same model as step 3, more data, retrained monthly
       - model_AC  : model_C + calibration (Option A): its range is widened or
                     narrowed by the size of its own past misses, so that about
                     80% of past outcomes would have landed inside.

Success test, fixed BEFORE looking at results:
  A model version is "good" for a commodity if, at the 3- and 6-month horizons
  (the ones that matter for buying ahead), it
    (a) has a lower pinball loss than the best history benchmark, and
    (b) has coverage between 75% and 85%.

How to run (from the project folder). Takes a few minutes:
  python src/analysis/step3b_forecast_v2.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

PRICES_FILE = "data/prices_monthly.csv"
DATA_START = "1980-01-01"     # Option C: learn from 1980 onwards
FORECAST_START = "2005-01-01" # forecasts from 2005 give 5 years of past misses for calibration
TEST_START, TEST_END = "2010-01-01", "2026-11-01"
HORIZONS = [1, 3, 6]
QUANTILES = [0.10, 0.50, 0.90]
COMMODITIES = ["palm_oil", "crude_oil"]
HALF_LIFE_MONTHS = 60         # weighted history: a change 5 years old counts half

prices = pd.read_csv(PRICES_FILE, index_col="date", parse_dates=True)
logp = np.log(prices)


def make_features(commodity):
    """Same 14 signals as step 3."""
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


def weighted_quantiles(values, weights, qs):
    """Quantiles where some data points count more than others."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, cum, v)


def run_one(commodity, h):
    """Walk forward month by month for one commodity and one horizon."""
    X_all = make_features(commodity)
    y_all = logp[commodity].shift(-h) - logp[commodity]   # change over the next h months
    usable = X_all.notna().all(axis=1)
    months = X_all.index[(X_all.index >= FORECAST_START) & (X_all.index <= TEST_END)]
    rows = []
    for date in months:
        # Only rows whose outcome is known by `date`: start month at least h months earlier
        last_known = date - pd.DateOffset(months=h)
        known = X_all.index[(X_all.index >= DATA_START) & (X_all.index <= last_known)
                            & usable & y_all.notna()]
        y_known = y_all.loc[known].values

        # History benchmarks
        hist = np.quantile(y_known, QUANTILES)
        same_month = known.month == date.month
        seasonal = np.quantile(y_known[same_month], QUANTILES)
        age = np.array([(date.year - d.year) * 12 + date.month - d.month for d in known])
        weighted = weighted_quantiles(y_known, 0.5 ** (age / HALF_LIFE_MONTHS), QUANTILES)

        # ML model, retrained this month
        x_now = X_all.loc[[date]]
        model = []
        for q in QUANTILES:
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                max_leaf_nodes=8, min_samples_leaf=20, random_state=0)
            m.fit(X_all.loc[known], y_known)
            model.append(m.predict(x_now)[0])
        model = np.sort(model)

        row = dict(commodity=commodity, horizon=h, date=date, actual=y_all.loc[date])
        for name, qv in [("hist", hist), ("seasonal", seasonal), ("weighted", weighted), ("model_C", model)]:
            row.update({f"{name}_q10": qv[0], f"{name}_q50": qv[1], f"{name}_q90": qv[2]})
        rows.append(row)
    df = pd.DataFrame(rows).set_index("date")

    # Calibration (Option A): use model_C's own past misses, known by each month
    miss = np.maximum(df["model_C_q10"] - df["actual"], df["actual"] - df["model_C_q90"])
    adj = []
    for date in df.index:
        last_known = date - pd.DateOffset(months=h)
        past = miss[(miss.index <= last_known)].dropna().values
        if len(past) < 24:
            adj.append(np.nan)            # not enough past misses yet
        else:
            level = min(1.0, 0.8 * (1 + 1 / len(past)))
            adj.append(np.quantile(past, level))
    df["calibration_shift"] = adj
    df["model_AC_q10"] = df["model_C_q10"] - df["calibration_shift"]
    df["model_AC_q50"] = df["model_C_q50"]
    df["model_AC_q90"] = df["model_C_q90"] + df["calibration_shift"]
    return df.reset_index()


if __name__ == "__main__":
    jobs = [(c, h) for c in COMMODITIES for h in HORIZONS]
    print(f"Running {len(jobs)} forecast jobs in parallel. This takes a few minutes...")
    parts = Parallel(n_jobs=-1, verbose=5)(delayed(run_one)(c, h) for c, h in jobs)
    fc = pd.concat(parts, ignore_index=True)
    fc.to_csv("outputs/step3b_forecasts.csv", index=False)

    # ---- Score on the test period only --------------------------------------------
    def pinball(actual, pred, q):
        d = actual - pred
        return np.mean(np.maximum(q * d, (q - 1) * d))

    test = fc[(fc["date"] >= TEST_START) & fc["actual"].notna()]
    names = ["hist", "seasonal", "weighted", "model_C", "model_AC"]
    rows = []
    for (c, h), g in test.groupby(["commodity", "horizon"]):
        losses = {n: np.mean([pinball(g["actual"], g[f"{n}_q{int(q*100)}"], q) for q in QUANTILES]) for n in names}
        best_bench = min(losses["hist"], losses["seasonal"], losses["weighted"])
        for n in names:
            inside = ((g["actual"] >= g[f"{n}_q10"]) & (g["actual"] <= g[f"{n}_q90"])).mean() * 100
            row = dict(commodity=c, horizon=h, forecaster=n,
                       pinball_loss=round(losses[n] * 100, 3),
                       skill_vs_hist_pct=round((1 - losses[n] / losses["hist"]) * 100, 1),
                       skill_vs_best_bench_pct=round((1 - losses[n] / best_bench) * 100, 1),
                       coverage_pct=round(inside, 1),
                       range_width_pct=round((g[f"{n}_q90"] - g[f"{n}_q10"]).mean() * 100, 1),
                       direction_hit_pct=round((np.sign(g[f"{n}_q50"]) == np.sign(g["actual"])).mean() * 100, 1))
            if n.startswith("model") and h in (3, 6):
                row["passes_test"] = "YES" if (losses[n] < best_bench and 75 <= inside <= 85) else "no"
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv("outputs/step3b_scores.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.fillna("").to_string(index=False))
    print("\nSaved: outputs/step3b_forecasts.csv and outputs/step3b_scores.csv")
