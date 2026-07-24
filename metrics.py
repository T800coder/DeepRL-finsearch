"""metrics.py -- returns + risk metrics, as required by the brief."""

import numpy as np


def compute_metrics(equity_curve, periods_per_year=252, rf_annual=0.0):
    equity = np.asarray(equity_curve, dtype=np.float64)
    rets = np.diff(np.log(equity))
    n_days = len(rets)
    total_return = equity[-1] / equity[0] - 1.0
    years = n_days / periods_per_year
    cagr = (equity[-1] / equity[0]) ** (1 / years) - 1.0 if years > 0 else np.nan
    ann_vol = rets.std(ddof=1) * np.sqrt(periods_per_year) if n_days > 1 else np.nan
    ann_ret_arith = rets.mean() * periods_per_year
    sharpe = (ann_ret_arith - rf_annual) / ann_vol if ann_vol and ann_vol > 0 else np.nan
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1.0
    max_drawdown = drawdown.min()
    return {
        "Total Return": total_return, "CAGR": cagr, "Annualised Volatility": ann_vol,
        "Sharpe Ratio": sharpe, "Max Drawdown": max_drawdown,
    }
