"""
STEP 3: Forecast a RANGE of future prices, not one number.

For every month from Jan 2010 to Nov 2026, and for 3 horizons (1, 3 and 6 months
ahead), we predict three numbers about the future price change:
  - q10: a pessimistic-low case  (only 10% chance the change is lower)
  - q50: the middle case         (50/50)
  - q90: an optimistic-high case (only 10% chance the change is higher)

We compare two forecasters:
  A. "History" baseline: assume the future change looks like all past changes.
     It ignores what is happening right now.
  B. "Model": a machine-learning model (gradient boosting) that looks at current
     signals: recent trend, how far the price is from its usual level, how jumpy
     it has been, what the other commodities are doing, and the calendar month.

The rule that keeps this honest (walk-forward):
  At the start of each test year, we train using ONLY data whose outcome was
  already known by then. Then we forecast every month of that year. The model
  never sees the future.

How to run (from the project folder):
  python src/analysis/step3_forecast.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PRICES_FILE = "data/prices_monthly.csv"
TRAIN_START = "2000-01-01"
TEST_YEARS = range(2010, 2027)
HORIZONS = [1, 3, 6]                 # months ahead
QUANTILES = [0.10, 0.50, 0.90]
COMMODITIES = ["palm_oil", "crude_oil"]

prices = pd.read_csv(PRICES_FILE, index_col="date", parse_dates=True)
logp = np.log(prices)                # logs make % changes add up neatly


# ---- 1. Signals (features): only use what is known at month t --------------------
def make_features(commodity):
    p = logp[commodity]
    monthly_change = p.diff()
    f = pd.DataFrame(index=p.index)
    # Trend: how much the price moved over the last 1, 3, 6, 12 months
    for k in [1, 3, 6, 12]:
        f[f"change_{k}m"] = p - p.shift(k)
    # Level: how far today's price is above or below its 12- and 36-month average
    f["vs_avg_12m"] = p - p.rolling(12).mean()
    f["vs_avg_36m"] = p - p.rolling(36).mean()
    # Jumpiness: how much the price has been swinging lately
    f["swing_6m"] = monthly_change.rolling(6).std()
    f["swing_12m"] = monthly_change.rolling(12).std()
    # Other commodities: oil prices affect palm oil (biodiesel) and vice versa
    other = "crude_oil" if commodity == "palm_oil" else "palm_oil"
    f["other_change_3m"] = logp[other] - logp[other].shift(3)
    f["other_change_12m"] = logp[other] - logp[other].shift(12)
    # Substitute: palm oil vs soybean oil (buyers switch between them)
    f["vs_soybean"] = p - logp["soybean_oil"]
    f["soybean_change_3m"] = logp["soybean_oil"] - logp["soybean_oil"].shift(3)
    # Calendar month: harvest seasons can matter
    f["month"] = f.index.month
    return f


# ---- 2. Walk-forward forecasting ---------------------------------------------------
rows = []
for commodity in COMMODITIES:
    X_all = make_features(commodity)
    for h in HORIZONS:
        # What we want to predict: the % change (in log terms) over the next h months
        y_all = logp[commodity].shift(-h) - logp[commodity]

        for year in TEST_YEARS:
            fit_date = pd.Timestamp(f"{year}-01-01")
            # Training rows: outcome must be known by fit_date, so the start month
            # must be at least h months before it.
            last_train = fit_date - pd.DateOffset(months=h)
            train = X_all.index[(X_all.index >= TRAIN_START) & (X_all.index <= last_train)]
            train = train[X_all.loc[train].notna().all(axis=1) & y_all.loc[train].notna()]
            test = X_all.index[(X_all.index.year == year) & (X_all.index <= "2026-11-01")]

            X_train, y_train = X_all.loc[train], y_all.loc[train]

            # A. History baseline: quantiles of all past h-month changes
            hist_q = np.quantile(y_train, QUANTILES)

            # B. Model: one gradient-boosting model per quantile
            model_q = []
            for q in QUANTILES:
                m = HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                    max_leaf_nodes=8, min_samples_leaf=20, random_state=0)
                m.fit(X_train, y_train)
                model_q.append(m.predict(X_all.loc[test]))
            model_q = np.sort(np.column_stack(model_q), axis=1)   # keep q10 <= q50 <= q90

            for i, date in enumerate(test):
                rows.append(dict(
                    commodity=commodity, horizon=h, date=date,
                    actual=y_all.loc[date],          # NaN for the last few months
                    hist_q10=hist_q[0], hist_q50=hist_q[1], hist_q90=hist_q[2],
                    model_q10=model_q[i, 0], model_q50=model_q[i, 1], model_q90=model_q[i, 2]))

fc = pd.DataFrame(rows)
fc.to_csv("outputs/step3_forecasts.csv", index=False)
print(f"Saved {len(fc)} forecasts to outputs/step3_forecasts.csv\n")


# ---- 3. Score the forecasts ---------------------------------------------------------
def pinball(actual, pred, q):
    """Penalty for a quantile forecast: lower is better."""
    diff = actual - pred
    return np.mean(np.maximum(q * diff, (q - 1) * diff))

scored = fc.dropna(subset=["actual"])
results = []
for (commodity, h), g in scored.groupby(["commodity", "horizon"]):
    loss = {}
    for who in ["hist", "model"]:
        loss[who] = np.mean([pinball(g["actual"], g[f"{who}_q{int(q*100)}"], q) for q in QUANTILES])
        inside = ((g["actual"] >= g[f"{who}_q10"]) & (g["actual"] <= g[f"{who}_q90"])).mean()
        results.append(dict(
            commodity=commodity, horizon_months=h, forecaster=who,
            pinball_loss=round(loss[who] * 100, 3),
            coverage_10_90_pct=round(inside * 100, 1),
            avg_range_width_pct=round((g[f"{who}_q90"] - g[f"{who}_q10"]).mean() * 100, 1),
            direction_hit_pct=round((np.sign(g[f"{who}_q50"]) == np.sign(g["actual"])).mean() * 100, 1),
        ))
    results[-1]["skill_vs_history_pct"] = round((1 - loss["model"] / loss["hist"]) * 100, 1)

res = pd.DataFrame(results)
res.to_csv("outputs/step3_forecast_scores.csv", index=False)
pd.set_option("display.width", 200)
print(res.fillna("").to_string(index=False))
print("\nSaved scores to outputs/step3_forecast_scores.csv")
