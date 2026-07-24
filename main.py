import numpy as np
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_price_series, add_technical_features, split_last_n_weeks, FEATURE_COLS
from env import TradingEnv
from dqn_trader import train_dqn_trader, greedy_policy
from arima_benchmark import fit_and_forecast_arima, simulate_signal_policy
from lstm_benchmark import make_windows, train_lstm, predict_lstm
from metrics import compute_metrics

RESULTS = {}
META = {}


def main():
    df = load_price_series()
    feat = add_technical_features(df)
    train_df, test_df = split_last_n_weeks(feat, n_weeks=6)
    META["n_train"] = len(train_df)
    META["n_test"] = len(test_df)
    META["train_dates"] = (str(train_df["Date"].iloc[0].date()), str(train_df["Date"].iloc[-1].date()))
    META["test_dates"] = (str(test_df["Date"].iloc[0].date()), str(test_df["Date"].iloc[-1].date()))
    print(f"Train: {len(train_df)} rows {META['train_dates']}  |  Test (past 6 wks): {len(test_df)} rows {META['test_dates']}")

    train_env = TradingEnv(train_df)
    test_env = TradingEnv(test_df)
    feat_mean = train_env.features.mean(axis=0)
    feat_std = train_env.features.std(axis=0)
    train_env.set_normalization(feat_mean, feat_std)
    test_env.set_normalization(feat_mean, feat_std)

    bh_result = test_env.run_full_episode(lambda obs: 2)
    RESULTS["Buy & Hold"] = bh_result["equity"]
    print(f"Buy & Hold: final equity = {bh_result['equity'][-1]:.4f}, trades = {bh_result['n_trades']}")

    print("\n--- Training DQN trading agent ---")
    q_net, dqn_train_curve = train_dqn_trader(train_env, num_episodes=150, verbose=True)
    dqn_test_result = test_env.run_full_episode(greedy_policy(q_net))
    RESULTS["DQN Agent"] = dqn_test_result["equity"]
    print(f"DQN Agent (test): final equity = {dqn_test_result['equity'][-1]:.4f}, trades = {dqn_test_result['n_trades']}")
    with open("/home/claude/trading_project/dqn_train_curve.json", "w") as f:
        json.dump(dqn_train_curve, f)

    print("\n--- Fitting ARIMA(2,0,2) benchmark ---")
    train_ret = train_df["ret_1d"].values
    test_ret = test_df["ret_1d"].values
    arima_forecasts = fit_and_forecast_arima(train_ret, test_ret, order=(2, 0, 2))
    arima_result = simulate_signal_policy(test_env, lambda t: 2 if arima_forecasts[t] > 0 else 0)
    RESULTS["ARIMA(2,0,2)"] = arima_result["equity"]
    print(f"ARIMA: final equity = {arima_result['equity'][-1]:.4f}, trades = {arima_result['n_trades']}")

    print("\n--- Training LSTM benchmark ---")
    T = 20
    train_features = train_env.features
    train_targets = train_df["ret_1d"].shift(-1).values
    valid = ~np.isnan(train_targets)
    train_features_v, train_targets_v = train_features[valid], train_targets[valid]
    f_mean, f_std = train_features_v.mean(axis=0), train_features_v.std(axis=0)
    train_features_n = (train_features_v - f_mean) / (f_std + 1e-8)
    X_train, y_train = make_windows(train_features_n, train_targets_v, T=T)
    lstm_net = train_lstm(X_train, y_train, hidden=16, epochs=12, batch_size=64, lr=2e-3, verbose=True)

    test_features = test_env.features
    combined = np.concatenate([train_features[-T:], test_features], axis=0)
    combined_n = (combined - f_mean) / (f_std + 1e-8)
    X_test, _ = make_windows(combined_n, np.zeros(len(combined_n)), T=T)
    lstm_forecasts = predict_lstm(lstm_net, X_test)
    lstm_result = simulate_signal_policy(test_env, lambda t: 2 if lstm_forecasts[t] > 0 else 0)
    RESULTS["LSTM"] = lstm_result["equity"]
    print(f"LSTM: final equity = {lstm_result['equity'][-1]:.4f}, trades = {lstm_result['n_trades']}")

    print("\n--- Metrics (past-6-weeks test period) ---")
    metrics_all = {}
    for name, eq in RESULTS.items():
        m = compute_metrics(eq)
        metrics_all[name] = m
        print(f"{name:15s} | Total Ret {m['Total Return']*100:7.2f}% | CAGR {m['CAGR']*100:7.2f}% | "
              f"Vol {m['Annualised Volatility']*100:6.2f}% | Sharpe {m['Sharpe Ratio']:6.3f} | "
              f"MaxDD {m['Max Drawdown']*100:7.2f}%")

    with open("/home/claude/trading_project/metrics_all.json", "w") as f:
        json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in metrics_all.items()}, f, indent=2)
    with open("/home/claude/trading_project/meta.json", "w") as f:
        json.dump(META, f, indent=2)

    plt.figure(figsize=(9, 5))
    dates = test_df["Date"].values[: len(next(iter(RESULTS.values())))]
    colors = {"Buy & Hold": "#999999", "DQN Agent": "#1f4e79", "ARIMA(2,0,2)": "#c0392b", "LSTM": "#1b7a72"}
    for name, eq in RESULTS.items():
        plt.plot(dates, eq, label=name, color=colors.get(name), linewidth=2, marker='o', markersize=3)
    plt.xlabel("Date")
    plt.ylabel("Portfolio value (starting = 1.0)")
    plt.title("End-Term: Strategy Comparison — Past 6 Weeks of NIFTY100")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("/home/claude/trading_project/equity_curves.png", dpi=150)

    plt.figure(figsize=(8, 4.5))
    ep_rewards = np.array(dqn_train_curve)
    window = 10
    mov = np.convolve(ep_rewards, np.ones(window) / window, mode="valid")
    plt.plot(ep_rewards, color="#8fb8de", alpha=0.5, label="Episode final portfolio value")
    plt.plot(np.arange(window - 1, len(ep_rewards)), mov, color="#1f4e79", linewidth=2, label=f"{window}-ep moving avg")
    plt.axhline(1.0, color="grey", linestyle="--", linewidth=1)
    plt.xlabel("Training episode")
    plt.ylabel("Final portfolio value (train)")
    plt.title("DQN Trading Agent — Training Progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("/home/claude/trading_project/dqn_training_curve.png", dpi=150)

    print("\nDone.")


if __name__ == "__main__":
    main()
