"""Portfolio risk measures computed from daily returns."""
import numpy as np
import pandas as pd


def portfolio_returns(prices: pd.DataFrame, weights: dict) -> pd.Series:
    """Daily returns of a portfolio rebalanced to fixed weights each day."""
    w = pd.Series(weights, dtype=float)
    if not np.isclose(w.sum(), 1):
        raise ValueError("weights must sum to 1")
    return prices[w.index].pct_change().dropna() @ w


def var(returns: pd.Series, confidence=0.95) -> float:
    """Historical one-day Value at Risk, as a positive loss fraction."""
    return float(-np.quantile(returns, 1 - confidence))


def cvar(returns: pd.Series, confidence=0.95) -> float:
    """Average loss on days at or beyond VaR."""
    threshold = -var(returns, confidence)
    return float(-returns[returns <= threshold].mean())


def max_drawdown(returns: pd.Series) -> float:
    wealth = np.concatenate([[1.0], np.cumprod(1 + returns.to_numpy())])
    return float((1 - wealth / np.maximum.accumulate(wealth)).max())


def beta(returns: pd.Series, market: pd.Series) -> float:
    return float(returns.cov(market) / market.var())


def stress(weights: dict, shocks: dict) -> float:
    """Portfolio return under instantaneous per-asset shocks."""
    return float(sum(w * shocks.get(a, 0.0) for a, w in weights.items()))
