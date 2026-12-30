"""
STEP 7b: Does adding news to the ML model improve the forecasts?

Three versions of the ML model A+C (complex model, learns from 1980, calibrated),
all retrained every month in exactly the same way:
  ML (no news)     : the 14 price signals, as before
  ML + News-H      : + 4 news signals from HEADLINES (exist from Oct 2019)
  ML + News-L      : + 4 news signals from WEB LINKS (exist from Feb 2015)
News signals for each commodity: attention, risk, mood, spike (see step 7).
Months before the news exists are left empty; the model handles empty values.
A news signal is used in a monthly retrain only once at least 24 months of it are
in the training data (before that the model runs without it).

Timing: the forecast made at the end of month t uses news up to the end of month t.

Forecasts are made from Jan 2021 (so the calibration has 3 years of past misses),
but only Jan 2024 - Nov 2026 is SCORED (the user's test period).
History forecasts (seasonal for palm oil, plain for crude oil) come from step 3b
and are scored on the same months.

Pass test (approved Dec 28, 2026): a news version passes only if, at BOTH 3 and 6
months ahead, it has a lower pinball loss than history AND coverage of 75-85%.

How to run (from the project folder, after steps 3b and 7). Takes a few minutes:
  python src/experiments/step7b_news_ml_test.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

DATA_START = "1980-01-01"
FORECAST_START = "2021-01-01"
SCORE_START, END = "2024-01-01", "2026-11-01"
HORIZONS = [1, 3, 6]
MIN_NEWS_MONTHS = 24       # use a news signal only after 2 years of it
QUANTILES = [0.10, 0.50, 0.90]
COMMODITIES = {"palm_oil": "palm", "crude_oil": "crude"}
HISTORY = {"palm_oil": "seasonal", "crude_oil": "hist"}
NEWS_FILES = {"ML + News-H": "data/news_signals_A_headlines.csv",
              "ML + News-L": "data/news_signals_B_links.csv"}

prices = pd.read_csv("data/prices_monthly.csv", index_col="date", parse_dates=True)
logp = np.log(prices)
news = {name: pd.read_csv(f, index_col=0, parse_dates=True) for name, f in NEWS_FILES.items()}


def price_features(commodity):
    """The same 14 signals as steps 3 and 3b."""
    p = logp[commodity]
    f = pd.DataFrame(index=p.index)
    for k in [1, 3, 6, 12]:
        f[f"change_{k}m"] = p - p.shift(k)
    f["vs_avg_12m"] = p - p.rolling(12).mean()
    f["vs_avg_36m"] = p - p.rolling(36).mean()
    f["swing_6m"] = p.diff().rolling(6).std()
    f["swing_12m"] = p.diff().rolling(12).std()
    other = "crude_oil" if commodity == "palm_oil" else "palm_oil"
    f["other_change_3m"] = logp[other] - logp[other].shift(3)
    f["other_change_12m"] = logp[other] - logp[other].shift(12)
    f["vs_soybean"] = p - logp["soybean_oil"]
    f["soybean_change_3m"] = logp["soybean_oil"] - logp["soybean_oil"].shift(3)
    f["month"] = f.index.month
    return f


def features(commodity, version):
    f = price_features(commodity)
    if version != "ML (no news)":
        c = COMMODITIES[commodity]
        n = news[version][[f"{c}_attention", f"{c}_risk", f"{c}_mood", f"{c}_spike"]]
        f = f.join(n, how="left")          # empty before the news exists
    return f


def run(commodity, h, version):
    X_all = features(commodity, version)
    y_all = logp[commodity].shift(-h) - logp[commodity]
    price_ok = X_all[price_features(commodity).columns].notna().all(axis=1)
    months = X_all.index[(X_all.index >= FORECAST_START) & (X_all.index <= END)]
    rows = []
    for date in months:
        last_known = date - pd.DateOffset(months=h)
        known = X_all.index[(X_all.index >= DATA_START) & (X_all.index <= last_known)
                            & price_ok & y_all.notna()]
        use = [col for col in X_all.columns if X_all.loc[known, col].notna().sum() >= MIN_NEWS_MONTHS]
        preds = []
        for q in QUANTILES:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200,
                                              learning_rate=0.05, max_leaf_nodes=8,
                                              min_samples_leaf=20, random_state=0)
            m.fit(X_all.loc[known, use], y_all.loc[known])
            preds.append(m.predict(X_all.loc[[date], use])[0])
        preds = np.sort(preds)
        rows.append(dict(date=date, actual=y_all.loc[date], q10=preds[0], q50=preds[1], q90=preds[2]))
    df = pd.DataFrame(rows).set_index("date")
    # Calibration (option A): widen or narrow by the size of past misses known so far
    miss = np.maximum(df["q10"] - df["actual"], df["actual"] - df["q90"])
    shift = []
    for date in df.index:
        past = miss[miss.index <= date - pd.DateOffset(months=h)].dropna().values
        shift.append(np.quantile(past, min(1.0, 0.8 * (1 + 1 / len(past)))) if len(past) >= 24 else np.nan)
    df["q10"], df["q90"] = df["q10"] - np.array(shift), df["q90"] + np.array(shift)
    df["commodity"], df["horizon"], df["version"] = commodity, h, version
    return df.reset_index()


if __name__ == "__main__":
    versions = ["ML (no news)", "ML + News-H", "ML + News-L"]
    jobs = [(c, h, v) for c in COMMODITIES for h in HORIZONS for v in versions]
    print(f"Running {len(jobs)} jobs in parallel (a few minutes)...")
    parts = Parallel(n_jobs=-1, verbose=5)(delayed(run)(*j) for j in jobs)
    fc = pd.concat(parts, ignore_index=True)

    # Add the history forecasts from step 3b for the same months
    old = pd.read_csv("outputs/step3b_forecasts.csv", parse_dates=["date"])
    hist_rows = []
    for c in COMMODITIES:
        src = HISTORY[c]
        g = old[old.commodity == c][["date", "horizon", "actual", f"{src}_q10", f"{src}_q50", f"{src}_q90"]].copy()
        g.columns = ["date", "horizon", "actual", "q10", "q50", "q90"]
        g["commodity"], g["version"] = c, "History"
        hist_rows.append(g[g.date >= FORECAST_START])
    fc = pd.concat([fc] + hist_rows, ignore_index=True)
    fc.to_csv("outputs/step7b_forecasts.csv", index=False)

    # ---- Score on Jan 2024 - Nov 2026 -------------------------------------------------
    def pinball(a, p, q):
        d = a - p
        return np.mean(np.maximum(q * d, (q - 1) * d))

    test = fc[(fc.date >= SCORE_START) & fc.actual.notna()]
    rows = []
    for (c, h, v), g in test.groupby(["commodity", "horizon", "version"]):
        loss = np.mean([pinball(g.actual, g[f"q{int(q*100)}"], q) for q in QUANTILES])
        cov = ((g.actual >= g.q10) & (g.actual <= g.q90)).mean() * 100
        rows.append(dict(commodity=c, horizon=h, version=v, months_scored=len(g),
                         pinball_loss=round(loss * 100, 3), coverage_pct=round(cov, 1),
                         range_width_pct=round((g.q90 - g.q10).mean() * 100, 1),
                         direction_hit_pct=round((np.sign(g.q50) == np.sign(g.actual)).mean() * 100, 1)))
    res = pd.DataFrame(rows)
    hist_loss = res[res.version == "History"].set_index(["commodity", "horizon"])["pinball_loss"]
    res["skill_vs_history_pct"] = [round((1 - r.pinball_loss / hist_loss[(r.commodity, r.horizon)]) * 100, 1)
                                   for r in res.itertuples()]
    order = {"History": 0, "ML (no news)": 1, "ML + News-H": 2, "ML + News-L": 3}
    res = res.sort_values(["commodity", "horizon"], key=lambda s: s).sort_values(
        ["commodity", "horizon", "version"], key=lambda s: s.map(order) if s.name == "version" else s)
    res.to_csv("outputs/step7b_scores.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nFORECAST SCORES, Jan 2024 - Nov 2026 (pinball loss: lower is better)\n")
    print(res.to_string(index=False))

    print("\nPASS TEST: beats history at BOTH 3 and 6 months, coverage 75-85%\n")
    for c in COMMODITIES:
        for v in ["ML + News-H", "ML + News-L"]:
            checks = []
            for h in [3, 6]:
                r = res[(res.commodity == c) & (res.horizon == h) & (res.version == v)].iloc[0]
                checks.append(r.pinball_loss < hist_loss[(c, h)] and 75 <= r.coverage_pct <= 85)
            print(f"  {c:9s} {v:12s}: 3 months {'pass' if checks[0] else 'fail'}, "
                  f"6 months {'pass' if checks[1] else 'fail'} -> {'PASSES' if all(checks) else 'does not pass'}")
    print("\nSaved: outputs/step7b_forecasts.csv, outputs/step7b_scores.csv")
