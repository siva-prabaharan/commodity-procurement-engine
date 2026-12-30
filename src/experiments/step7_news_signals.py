"""
STEP 7: Turn the BigQuery news counts into monthly news signals, for both versions.

  Version A (headlines): files data/news_*.csv (and new_2022.csv), Oct 2019 - Nov 2026.
     GDELT stores headlines only from mid-September 2019, so A starts in Oct 2019,
     the first full month.
  Version B (web links): file data/newslinks_2015_2026.csv (or news_links_...), Feb 2015 - Nov 2026.

Signals per commodity and month (formulas are in the Project Log):
  attention   = commodity articles / all articles x 100
  risk        = commodity risk articles / commodity articles x 100
  mood        = average tone of the commodity articles
  spike       = this month's attention / its average over the previous 12 months
                (1 = normal, 3 = three times the usual attention; only past months used)

Check, fixed before running: links (B) are a good stand-in for headlines (A) if
their monthly attention moves together, correlation of at least 0.7 for BOTH
commodities over Oct 2019 - Nov 2026.

How to run (from the project folder):
  python src/experiments/step7_news_signals.py
"""
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMMODITIES = {"palm": "Palm oil", "crude": "Crude oil"}
A_START = "2019-10"
THRESHOLD = 0.7


def load(files):
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["month"] = pd.to_datetime(df["month"] + "-01")
    return df.drop_duplicates("month").set_index("month").sort_index()


def signals(raw):
    out = pd.DataFrame(index=raw.index)
    out["days_read"] = raw["days_read"]
    for c in COMMODITIES:
        att = raw[f"{c}_articles"] / raw["all_articles"] * 100
        out[f"{c}_attention"] = att
        out[f"{c}_risk"] = raw[f"{c}_risk_articles"] / raw[f"{c}_articles"] * 100
        out[f"{c}_mood"] = raw[f"{c}_tone"]
        out[f"{c}_spike"] = att / att.shift(1).rolling(12).mean()   # previous 12 months only
    return out


# ---- 1. Load both versions ---------------------------------------------------------
link_files = sorted(glob.glob("data/news*links_20*.csv"))     # newslinks_2015_2026.csv
headline_files = sorted(f for f in glob.glob("data/new*_20*.csv") if "links" not in f)
print("Headline files:", headline_files)
print("Link files:    ", link_files)

A = signals(load(headline_files).loc[A_START:])   # cut BEFORE calculating, so spikes never compare with pre-2019 zeros
B = signals(load(link_files))
A.round(5).to_csv("data/news_signals_A_headlines.csv")
B.round(5).to_csv("data/news_signals_B_links.csv")
print(f"\nVersion A (headlines): {A.index.min():%b %Y} to {A.index.max():%b %Y}, {len(A)} months")
print(f"Version B (links):     {B.index.min():%b %Y} to {B.index.max():%b %Y}, {len(B)} months")
few = B[B["days_read"] < 10]
print("Months with fewer than 10 days read (less precise):",
      ", ".join(f"{d:%b %Y} ({n} days)" for d, n in few["days_read"].items()))

# ---- 2. Do links move together with headlines? -------------------------------------
both = A.join(B, lsuffix="_A", rsuffix="_B", how="inner")
print(f"\nCOMPARISON A vs B, {both.index.min():%b %Y} to {both.index.max():%b %Y} ({len(both)} months)")
print("Correlation: 1 = always move together, 0 = unrelated\n")
rows = []
for c, name in COMMODITIES.items():
    row = {"commodity": name}
    for s in ["attention", "spike", "risk", "mood"]:
        row[s] = round(both[f"{c}_{s}_A"].corr(both[f"{c}_{s}_B"]), 2)
    row["avg articles A"] = round((both[f"{c}_attention_A"]).mean() / (both[f"{c}_attention_B"]).mean(), 2)
    rows.append(row)
comp = pd.DataFrame(rows).rename(columns={"avg articles A": "A finds x as many as B"})
print(comp.to_string(index=False))
comp.to_csv("outputs/step7_news_comparison.csv", index=False)

ok = all(r["attention"] >= THRESHOLD for r in rows)
print(f"\nCHECK: attention correlation >= {THRESHOLD} for both commodities -> "
      f"{'PASS: links are a good stand-in, Option B can be used' if ok else 'FAIL: use only Option A (headlines)'}")

# ---- 3. Chart: attention, both versions ---------------------------------------------
ink, quiet, grid = "#191919", "#666666", "#e8e8e8"
colA, colB = "#257de0", "#f47230"
fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
for ax, (c, name) in zip(axes, COMMODITIES.items()):
    ax.plot(B.index, B[f"{c}_attention"], color=colB, lw=1.6, label="B: web links")
    ax.plot(A.index, A[f"{c}_attention"], color=colA, lw=2, label="A: headlines")
    ax.set_title(f"{name}: share of all news (%)", loc="left", fontsize=11.5, fontweight="bold", color=ink)
    ax.grid(axis="y", color=grid); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=quiet, length=0)
axes[0].legend(frameon=False, loc="upper left", fontsize=9.5)
fig.suptitle("News attention by month: headlines (from Oct 2019) vs web links (from 2015)",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=ink)
fig.text(0.01, 0.005, "Source: GDELT GKG 2.0 via BigQuery, every other day", fontsize=8.5, color=quiet)
plt.tight_layout(rect=[0, 0.02, 1, 0.95], h_pad=1.5)
plt.savefig("outputs/step7_news_attention.png", dpi=150)
print("\nSaved: data/news_signals_A_headlines.csv, data/news_signals_B_links.csv,")
print("       outputs/step7_news_comparison.csv, outputs/step7_news_attention.png")
