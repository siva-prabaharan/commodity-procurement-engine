"""
STEP 3c: Try the simple model (Option B) and compare EVERY forecaster so far.

New versions (all retrained every month):
  model_B    : simple model, learns from 2000, no calibration
  model_BC   : simple model, learns from 1980, no calibration      (B + C)
  model_AB   : simple model, learns from 2000, calibrated          (A + B)
  model_ABC  : simple model, learns from 1980, calibrated          (A + B + C)

Option B = a simpler model:
  - 5 signals instead of 14: change over 3 and 12 months, price vs 36-month
    average, jumpiness over 12 months, calendar month
  - each rule asks at most 2 questions (max_depth=2), 100 rules instead of 200,
    and every rule needs at least 40 months behind it (min_samples_leaf=40)

Reused from earlier runs (no need to recompute):
  hist, seasonal, weighted, model_C, model_AC  from outputs/step3b_forecasts.csv
  model_v1                                     from outputs/step3_forecasts.csv

Same pass test as step 3b, fixed in advance: at 3 and 6 months, lower pinball
loss than the best history benchmark AND coverage between 75% and 85%.

Winner for each commodity and horizon: the lowest pinball loss. Pinball loss
already punishes ranges that are too narrow or too wide, so no coverage filter
is needed. Coverage is still printed so you can check it.

How to run (from the project folder, after steps 3 and 3b):
  python src/analysis/step3c_compare_all.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

PRICES_FILE = "data/prices_monthly.csv"
FORECAST_START = "2005-01-01"
TEST_START, TEST_END = "2010-01-01", "2026-11-01"
HORIZONS = [1, 3, 6]
QUANTILES = [0.10, 0.50, 0.90]
COMMODITIES = ["palm_oil", "crude_oil"]

prices = pd.read_csv(PRICES_FILE, index_col="date", parse_dates=True)
logp = np.log(prices)


def make_simple_features(commodity):
    """Option B: only 5 signals."""
    p = logp[commodity]
    f = pd.DataFrame(index=p.index)
    f["change_3m"] = p - p.shift(3)
    f["change_12m"] = p - p.shift(12)
    f["vs_avg_36m"] = p - p.rolling(36).mean()
    f["swing_12m"] = p.diff().rolling(12).std()
    f["month"] = f.index.month
    return f


def calibrate(df, prefix, h):
    """Option A: widen (or narrow) the range by the size of past misses known so far."""
    miss = np.maximum(df[f"{prefix}_q10"] - df["actual"], df["actual"] - df[f"{prefix}_q90"])
    shift = []
    for date in df.index:
        past = miss[miss.index <= date - pd.DateOffset(months=h)].dropna().values
        if len(past) < 24:
            shift.append(np.nan)
        else:
            shift.append(np.quantile(past, min(1.0, 0.8 * (1 + 1 / len(past)))))
    shift = np.array(shift)
    return df[f"{prefix}_q10"] - shift, df[f"{prefix}_q50"], df[f"{prefix}_q90"] + shift


def run_simple(commodity, h, data_start):
    """Walk forward month by month with the simple model."""
    X_all = make_simple_features(commodity)
    y_all = logp[commodity].shift(-h) - logp[commodity]
    usable = X_all.notna().all(axis=1)
    months = X_all.index[(X_all.index >= FORECAST_START) & (X_all.index <= TEST_END)]
    rows = []
    for date in months:
        last_known = date - pd.DateOffset(months=h)
        known = X_all.index[(X_all.index >= data_start) & (X_all.index <= last_known)
                            & usable & y_all.notna()]
        preds = []
        for q in QUANTILES:
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=100, learning_rate=0.05,
                max_depth=2, max_leaf_nodes=4, min_samples_leaf=40, random_state=0)
            m.fit(X_all.loc[known], y_all.loc[known])
            preds.append(m.predict(X_all.loc[[date]])[0])
        preds = np.sort(preds)
        rows.append(dict(date=date, actual=y_all.loc[date],
                         q10=preds[0], q50=preds[1], q90=preds[2]))
    return commodity, h, data_start, pd.DataFrame(rows).set_index("date")


if __name__ == "__main__":
    # ---- 1. Run the simple model: learning from 2000 and from 1980 ------------------
    jobs = [(c, h, s) for c in COMMODITIES for h in HORIZONS for s in ["2000-01-01", "1980-01-01"]]
    print(f"Running {len(jobs)} simple-model jobs in parallel...")
    outs = Parallel(n_jobs=-1, verbose=5)(delayed(run_simple)(*j) for j in jobs)

    parts = []
    for c in COMMODITIES:
        for h in HORIZONS:
            r2000 = next(o[3] for o in outs if o[:3] == (c, h, "2000-01-01"))
            r1980 = next(o[3] for o in outs if o[:3] == (c, h, "1980-01-01"))
            df = pd.DataFrame(index=r2000.index)
            df["actual"] = r2000["actual"]
            for q in [10, 50, 90]:
                df[f"model_B_q{q}"] = r2000[f"q{q}"]
                df[f"model_BC_q{q}"] = r1980[f"q{q}"]
            df["model_AB_q10"], df["model_AB_q50"], df["model_AB_q90"] = calibrate(df, "model_B", h)
            df["model_ABC_q10"], df["model_ABC_q50"], df["model_ABC_q90"] = calibrate(df, "model_BC", h)
            df["commodity"], df["horizon"] = c, h
            parts.append(df.reset_index())
    new = pd.concat(parts, ignore_index=True)
    new.to_csv("outputs/step3c_forecasts.csv", index=False)

    # ---- 2. Bring in every earlier forecaster ----------------------------------------
    old = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])
    v1 = pd.read_csv("outputs/step3_forecasts.csv", parse_dates=["date"])
    v1 = v1[["commodity", "horizon", "date", "model_q10", "model_q50", "model_q90"]]
    v1.columns = ["commodity", "horizon", "date", "model_v1_q10", "model_v1_q50", "model_v1_q90"]
    allf = (old.merge(new.drop(columns="actual"), on=["commodity", "horizon", "date"])
               .merge(v1, on=["commodity", "horizon", "date"], how="left"))

    # ---- 3. Score everything on the same test months ---------------------------------
    def pinball(actual, pred, q):
        d = actual - pred
        return np.mean(np.maximum(q * d, (q - 1) * d))

    test = allf[(allf["date"] >= TEST_START) & allf["actual"].notna()]
    benches = ["hist", "seasonal", "weighted"]
    models = ["model_v1", "model_C", "model_AC", "model_B", "model_BC", "model_AB", "model_ABC"]
    rows, winners = [], []
    for (c, h), g in test.groupby(["commodity", "horizon"]):
        loss = {n: np.mean([pinball(g["actual"], g[f"{n}_q{int(q*100)}"], q) for q in QUANTILES])
                for n in benches + models}
        best_bench = min(loss[b] for b in benches)
        for n in benches + models:
            cov = ((g["actual"] >= g[f"{n}_q10"]) & (g["actual"] <= g[f"{n}_q90"])).mean() * 100
            row = dict(commodity=c, horizon=h, forecaster=n,
                       pinball_loss=round(loss[n] * 100, 3),
                       skill_vs_best_bench_pct=round((1 - loss[n] / best_bench) * 100, 1),
                       coverage_pct=round(cov, 1),
                       range_width_pct=round((g[f"{n}_q90"] - g[f"{n}_q10"]).mean() * 100, 1),
                       direction_hit_pct=round((np.sign(g[f"{n}_q50"]) == np.sign(g["actual"])).mean() * 100, 1),
                       passes_test="")
            if n in models and h in (3, 6):
                row["passes_test"] = "YES" if (loss[n] < best_bench and 75 <= cov <= 85) else "no"
            rows.append(row)
        here = [r for r in rows if r["commodity"] == c and r["horizon"] == h]
        win = min(here, key=lambda r: r["pinball_loss"])
        winners.append(dict(commodity=c, horizon=h, winner=win["forecaster"],
                            pinball_loss=win["pinball_loss"], coverage_pct=win["coverage_pct"],
                            skill_vs_best_bench_pct=win["skill_vs_best_bench_pct"]))

    res = pd.DataFrame(rows)
    res.to_csv("outputs/step3c_scores.csv", index=False)
    pd.DataFrame(winners).to_csv("outputs/step3c_winners.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nALL FORECASTERS\n")
    print(res.to_string(index=False))
    print("\nWINNERS (lowest pinball loss)\n")
    print(pd.DataFrame(winners).to_string(index=False))
    print("\nSaved: outputs/step3c_forecasts.csv, step3c_scores.csv, step3c_winners.csv")
