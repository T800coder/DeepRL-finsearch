"""
env.py -- Single-asset (NIFTY100 index) trading environment for the DQN agent.
State: [9 technical features] + [position] -> 10-dim. Action: 0=Sell/Flat, 1=Hold, 2=Buy/Long.
Reward: log portfolio return per step, minus a transaction cost on position changes.
"""

import numpy as np
from data import FEATURE_COLS


class TradingEnv:
    def __init__(self, df, feature_cols=FEATURE_COLS, transaction_cost=0.0010):
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.transaction_cost = transaction_cost
        self.features = self.df[feature_cols].values.astype(np.float64)
        self.close = self.df["Close"].values.astype(np.float64)
        self.n_steps = len(self.df) - 1
        self.obs_dim = len(feature_cols) + 1
        self.n_actions = 3
        self.feat_mean = None
        self.feat_std = None

    def set_normalization(self, mean, std):
        self.feat_mean = mean
        self.feat_std = std

    def _norm_features(self, t):
        f = self.features[t]
        if self.feat_mean is not None:
            f = (f - self.feat_mean) / (self.feat_std + 1e-8)
        return f

    def reset(self):
        self.t = 0
        self.position = 0
        self.portfolio_value = 1.0
        self.trade_count = 0
        return self._obs()

    def _obs(self):
        return np.concatenate([self._norm_features(self.t), [float(self.position)]])

    def step(self, action):
        assert action in (0, 1, 2)
        new_position = {0: 0, 1: self.position, 2: 1}[action]
        cost = self.transaction_cost if new_position != self.position else 0.0
        if new_position != self.position:
            self.trade_count += 1

        next_close = self.close[self.t + 1]
        cur_close = self.close[self.t]
        market_log_ret = np.log(next_close / cur_close)
        portfolio_log_ret = new_position * market_log_ret - cost
        self.portfolio_value *= np.exp(portfolio_log_ret)
        self.position = new_position
        self.t += 1

        done = self.t >= self.n_steps
        info = {"market_log_ret": market_log_ret, "portfolio_value": self.portfolio_value}
        return (self._obs() if not done else None), portfolio_log_ret, done, info

    def run_full_episode(self, policy_fn):
        obs = self.reset()
        equity, positions = [1.0], [0]
        dates = self.df["Date"].values
        while True:
            a = policy_fn(obs)
            obs, r, done, info = self.step(a)
            equity.append(info["portfolio_value"])
            positions.append(self.position)
            if done:
                break
        return {"dates": dates[: len(equity)], "equity": np.array(equity),
                "positions": np.array(positions), "n_trades": self.trade_count}
