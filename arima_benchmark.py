"""
arima_benchmark.py -- ARIMA(2,0,2) benchmark on daily log returns, walk-forward
one-step-ahead forecasts via statsmodels' .append(refit=False) (no look-ahead).
"""

import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")


def fit_and_forecast_arima(train_log_returns, test_log_returns, order=(2, 0, 2)):
    model = ARIMA(train_log_returns, order=order)
    fit = model.fit()
    forecasts = np.zeros(len(test_log_returns))
    current_fit = fit
    for i in range(len(test_log_returns)):
        fc = current_fit.get_forecast(steps=1)
        pm = fc.predicted_mean
        forecasts[i] = pm.iloc[0] if hasattr(pm, "iloc") else pm[0]
        current_fit = current_fit.append([test_log_returns[i]], refit=False)
    return forecasts


def simulate_signal_policy(env, signal_fn):
    obs = env.reset()
    equity, positions = [1.0], [0]
    t = 0
    while True:
        a = signal_fn(t)
        obs, r, done, info = env.step(a)
        equity.append(info["portfolio_value"])
        positions.append(env.position)
        t += 1
        if done:
            break
    return {"equity": np.array(equity), "positions": np.array(positions), "n_trades": env.trade_count}
