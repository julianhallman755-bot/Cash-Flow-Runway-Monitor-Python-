import pandas as pd
import pytest

from risklens import metrics


def test_var_and_cvar():
    r = pd.Series([i / 1000 for i in range(-50, 51)])
    assert metrics.var(r) == pytest.approx(0.045)
    assert metrics.cvar(r) == pytest.approx(0.0475)


def test_drawdown_includes_first_day_loss():
    assert metrics.max_drawdown(pd.Series([-0.1, 0.05])) == pytest.approx(0.1)


def test_beta_of_leveraged_market():
    market = pd.Series([0.01, -0.02, 0.015, 0.003])
    assert metrics.beta(market * 2, market) == pytest.approx(2)


def test_stress_and_bad_weights():
    assert metrics.stress({"A": 0.5, "B": 0.5}, {"A": -0.2}) == pytest.approx(-0.1)
    with pytest.raises(ValueError):
        metrics.portfolio_returns(pd.DataFrame({"A": [1, 2]}), {"A": 0.5})
