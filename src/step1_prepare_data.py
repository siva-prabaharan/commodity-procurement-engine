"""
STEP 1: Prepare the data.

What it does:
  1. Opens the World Bank Pink Sheet Excel file.
  2. Keeps only the 3 commodities we care about.
  3. Turns the dates like "2021M03" into real dates.
  4. Checks the data for problems (missing months, zero or negative prices).
  5. Saves a clean CSV file and a price chart.

How to run (from the project folder):
  python src/step1_prepare_data.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # draw charts to a file, no window needed
import matplotlib.pyplot as plt

RAW_FILE = "data/raw/CMO-Historical-Data-Monthly.xlsx"
CLEAN_FILE = "data/prices_monthly.csv"
CHART_FILE = "outputs/step1_price_chart.png"

# The exact column names in the World Bank file, and the short names we use.
COMMODITIES = {
    "Palm oil": "palm_oil",              # $ per tonne
    "Crude oil, average": "crude_oil",   # $ per barrel
    "Soybean oil": "soybean_oil",        # $ per tonne (our backup)
}

# ---- 1. Read the Excel sheet --------------------------------------------------
# The sheet has 4 rows of notes at the top, then a row of commodity names (row 5),
# then a row of units (row 6), then the data. So we read it "raw" with no header.
raw = pd.read_excel(RAW_FILE, sheet_name="Monthly Prices", header=None)
print("File note:", raw.iloc[3, 0])           # e.g. "Updated on December 02, 2026"

names = raw.iloc[4]                           # row 5 = commodity names
data = raw.iloc[6:].copy()                    # data starts on row 7
data.columns = names
data.columns.name = None                      # drop a leftover label from the raw sheet
data = data.rename(columns={names.iloc[0]: "period"})   # first column = the month

# ---- 2. Keep only our commodities --------------------------------------------
prices = data[["period"] + list(COMMODITIES)].rename(columns=COMMODITIES)

# ---- 3. Turn "2021M03" into a real date (1 March 2021) -------------------------
prices["date"] = pd.to_datetime(prices["period"].astype(str).str.replace("M", "-") + "-01")
prices = prices.drop(columns="period").set_index("date")

# Prices must be numbers. Anything that is not a number (the file uses "…" for
# "no data") becomes NaN, which means "missing".
prices = prices.apply(pd.to_numeric, errors="coerce")

# ---- 4. Check the data --------------------------------------------------------
print("\nDate range:", prices.index.min().date(), "to", prices.index.max().date())
print("Number of months:", len(prices))

expected = pd.date_range(prices.index.min(), prices.index.max(), freq="MS")
print("Months missing from the calendar:", len(expected.difference(prices.index)))
print("Missing prices per commodity:\n", prices.isna().sum().to_string())
print("Zero or negative prices:\n", (prices <= 0).sum().to_string())

print("\nSummary of 2010 onwards (our test period):")
print(prices["2010":].describe().round(1).to_string())

# ---- 5. Save the clean file and a chart --------------------------------------
prices.to_csv(CLEAN_FILE)
print("\nSaved clean data to", CLEAN_FILE)

recent = prices["2010":]
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(recent.index, recent["palm_oil"], color="#257de0", lw=2)
axes[0].set_title("Palm oil ($ per tonne)", loc="left")
axes[1].plot(recent.index, recent["crude_oil"], color="#f47230", lw=2)
axes[1].set_title("Crude oil, average ($ per barrel)", loc="left")
for ax in axes:
    ax.grid(axis="y", color="#e5e5e5")
fig.suptitle("Monthly prices, 2010 onwards (World Bank Pink Sheet)", x=0.01, ha="left")
plt.tight_layout()
plt.savefig(CHART_FILE, dpi=150)
print("Saved chart to", CHART_FILE)
