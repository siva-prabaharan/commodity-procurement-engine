"""
The backtest engine (used by step 2).

The story it simulates:
  - A company uses 1 unit of a commodity every month (1 tonne of palm oil,
    or 1 barrel of crude oil).
  - Every month, a buying "habit" (we call it a policy) decides how many units
    to buy at that month's price.
  - Extra units go into storage. The oldest stock is used first.
  - Storing a unit costs a % of its price per year (the storage cost).
  - A policy only sees prices up to the current month. It can never peek at
    the future. This rule is what makes the test honest.
  - Realistic timing (decision_delay=1, used from step 6 on): the decision is
    made at the END of the previous month with data up to then, and the stock
    is bought THIS month at this month's price. Example: decide at the end of
    February with data up to February, buy in March at March's price.

For every month, the engine records what the unit used that month really cost:
its purchase price + the storage it collected while waiting.
"""
import pandas as pd

TEST_START, TEST_END = "2010-01-01", "2026-11-01"
MAX_STOCK = 12   # never hold more than 12 months of stock


def backtest(prices, policy, storage_per_year=0.20, start=TEST_START, end=TEST_END,
             decision_delay=0):
    """Simulate one policy month by month. Returns a table with one row per month.
    decision_delay=0: decide with data up to this month, buy at this month's price (steps 2-5).
    decision_delay=1: decide with data up to LAST month, buy at this month's price (realistic)."""
    test_prices = prices.sort_index()[start:end]
    storage_per_month = storage_per_year / 12

    batches = []   # stock in storage: each batch is [month bought, price paid, units left]
    rows = []

    for month_number, (date, price) in enumerate(test_prices.items()):
        stock = sum(batch[2] for batch in batches)
        if decision_delay == 0:
            history = prices[:date]                  # prices up to this month
        else:
            history = prices[prices.index < date]    # prices up to the end of last month only

        # 1. Ask the policy how much to buy this month.
        buy = policy(history, stock, month_number, len(test_prices))
        buy = max(0.0, min(buy, MAX_STOCK - stock))   # can't buy negative or overfill
        if stock + buy < 1:                            # must always have this month's unit
            buy = 1 - stock
        if buy > 0:
            batches.append([month_number, price, buy])

        # 2. Use 1 unit, oldest stock first, and add up what it cost.
        need, purchase_cost, storage_cost = 1.0, 0.0, 0.0
        while need > 1e-9:
            batch = batches[0]
            take = min(need, batch[2])
            months_stored = month_number - batch[0]
            purchase_cost += take * batch[1]
            storage_cost += take * batch[1] * storage_per_month * months_stored
            batch[2] -= take
            need -= take
            if batch[2] <= 1e-9:
                batches.pop(0)    # batch used up

        rows.append(dict(date=date, price=price, purchase_cost=purchase_cost,
                         storage_cost=storage_cost, total_cost=purchase_cost + storage_cost))

    return pd.DataFrame(rows).set_index("date")


# ---- The simple habits (baselines) --------------------------------------------
def buy_every_month(history, stock, month_number, total_months):
    """Buy exactly what is needed this month."""
    return 1.0 - stock if stock < 1 else 0.0


def buy_ahead(k):
    """Every k months, buy k months of need in one go."""
    def policy(history, stock, month_number, total_months):
        if month_number % k == 0:
            months_left = total_months - month_number
            return min(k, months_left) - stock   # don't buy past the end of the test
        return 0.0
    return policy


# ---- Scoring ------------------------------------------------------------------
def score(result, reference=None):
    """Summarise a backtest into the numbers a procurement team cares about."""
    cost = result["total_cost"]
    out = {
        "avg_cost": cost.mean(),                          # average cost per unit
        "worst_5pct_month": cost.quantile(0.95),          # cost in the worst 5% of months
        "worst_12m_avg": cost.rolling(12).mean().max(),   # the most expensive year
    }
    if reference is not None:   # % saving compared with buying every month
        out["saving_vs_monthly_pct"] = (1 - cost.mean() / reference["total_cost"].mean()) * 100
    return out
