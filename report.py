"""Usage: python report.py [prices.csv]

The CSV needs a date column, one price column per asset, and a MARKET column.
Without a file, synthetic data is generated.
"""
import sys

import numpy as np
import pandas as pd

from risklens import metrics

WEIGHTS = {"TECH": 0.5, "BANK": 0.3, "BOND": 0.2}


def sample_prices(days=750, seed=42):
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0003, 0.01, days)
    params = {"TECH": (1.3, 0.008), "BANK": (1.0, 0.007), "BOND": (0.1, 0.003)}
    returns = {a: b * market + rng.normal(0, s, days) for a, (b, s) in params.items()}
    returns["MARKET"] = market
    index = pd.bdate_range("2023-01-02", periods=days, name="date")
    return 100 * (1 + pd.DataFrame(returns, index=index)).cumprod()


def main():
    if len(sys.argv) > 1:
        prices = pd.read_csv(sys.argv[1], index_col="date", parse_dates=True).sort_index()
    else:
        print("Using synthetic data\n")
        prices = sample_prices()
    r = metrics.portfolio_returns(prices, WEIGHTS)
    market = prices["MARKET"].pct_change().dropna()
    print(f"1-day VaR 95%:    {metrics.var(r):.2%}")
    print(f"1-day CVaR 95%:   {metrics.cvar(r):.2%}")
    print(f"Max drawdown:     {metrics.max_drawdown(r):.2%}")
    print(f"Beta:             {metrics.beta(r, market):.2f}")
    print(f"Equity shock:     {metrics.stress(WEIGHTS, {'TECH': -0.2, 'BANK': -0.15, 'BOND': 0.02}):.2%}")


if __name__ == "__main__":
    main()
