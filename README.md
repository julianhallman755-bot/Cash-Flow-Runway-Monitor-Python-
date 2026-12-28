# RiskLens

Portfolio risk report in Python with pandas and NumPy.

## Measures
Historical VaR and CVaR, maximum drawdown, beta, and shock-based stress tests.

## Run
    pip install -r requirements.txt
    python report.py              # synthetic data
    python report.py prices.csv   # your data
    pytest

## Limitations and next steps
Historical VaR assumes the past resembles the future. Weights are rebalanced
daily. No factor attribution or dashboard yet.
