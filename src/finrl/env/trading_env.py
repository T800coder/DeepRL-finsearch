"""Gymnasium-compliant single-asset trading environment and unified strategy simulator.

Guards v1 defects 1, 5, 6, 7, 10, 12:
  - Decide after close of day t, fill at Open_{t+1}, hold to Open_{t+2}.
  - Discrete(2) target position: 0 = flat (earns daily T-bill rate), 1 = long.
  - Training episodes sample a random 252-day window with random starting position.
  - Window end sets `truncated=True, terminated=False` so Q-targets still bootstrap.
  - Every strategy (rules, ARIMA, logistic, tree, random timing, exposure-matched, RL)
    is scored through the identical accounting function `simulate_positions`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from numpy.typing import NDArray

from finrl.data.features import FEATURE_COLS
from finrl.data.splits import FeatureScaler
from finrl.env.costs import BASE_COST_BPS, bps_to_rate, step_log_return

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SimulationResult:
    """Complete accounting output of one chronological evaluation pass."""

    dates: NDArray[Any]
    entry_dates: NDArray[Any]
    exit_dates: NDArray[Any]
    positions: FloatArray
    step_log_returns: FloatArray
    asset_log_returns: FloatArray
    rf_daily_logs: FloatArray
    turnovers: FloatArray
    costs_paid: FloatArray
    equity: FloatArray  # length N+1, starting at 1.0
    n_trades: int
    total_cost_paid: float
    avg_exposure: float


class TradingEnv(gym.Env[FloatArray, Any]):
    """Gymnasium environment for daily equity timing with next-open execution."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        scaler: FeatureScaler | None = None,
        cost_bps: float = BASE_COST_BPS,
        random_window: bool = False,
        window_length: int = 252,
        random_start_position: bool = False,
        vol_penalty: float = 0.0,
    ) -> None:
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.n_rows = len(self.df)
        if self.n_rows < 2:
            raise ValueError(f"TradingEnv requires at least 2 rows, got {self.n_rows}")

        raw_feats = self.df[list(FEATURE_COLS)].to_numpy(dtype=np.float64)
        self.features: FloatArray = scaler.transform(raw_feats) if scaler is not None else raw_feats
        self.open_entry: FloatArray = self.df["open_entry"].to_numpy(dtype=np.float64)
        self.open_exit: FloatArray = self.df["open_exit"].to_numpy(dtype=np.float64)
        self.rf_daily_log: FloatArray = self.df["rf_daily_log"].to_numpy(dtype=np.float64)
        self.cost_bps = float(cost_bps)
        self.cost_rate = bps_to_rate(self.cost_bps)

        self.random_window = random_window
        self.window_length = min(window_length, self.n_rows)
        self.random_start_position = random_start_position
        self.vol_penalty = float(vol_penalty)

        self.obs_dim = len(FEATURE_COLS) + 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float64
        )
        self.action_space = spaces.Discrete(2)

        self._rng = np.random.default_rng(0)
        self._start_idx = 0
        self._end_idx = self.n_rows
        self._cursor = 0
        self._position = 0.0
        self._equity = 1.0
        self._trade_count = 0

    def _obs_at(self, idx: int, position: float) -> FloatArray:
        obs = np.empty(self.obs_dim, dtype=np.float64)
        obs[:-1] = self.features[idx]
        obs[-1] = position
        return obs

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[FloatArray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self.random_window and self.n_rows > self.window_length:
            max_start = self.n_rows - self.window_length
            self._start_idx = int(self._rng.integers(0, max_start + 1))
            self._end_idx = self._start_idx + self.window_length
        else:
            self._start_idx = 0
            self._end_idx = self.n_rows

        if self.random_start_position:
            self._position = float(int(self._rng.integers(0, 2)))
        else:
            self._position = 0.0

        self._cursor = self._start_idx
        self._equity = 1.0
        self._trade_count = 0

        obs = self._obs_at(self._cursor, self._position)
        return obs, {"start_idx": self._start_idx, "start_position": self._position}

    def step(
        self, action: int
    ) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        act_int = int(action)
        if act_int not in (0, 1):
            raise ValueError(f"Action must be 0 (flat) or 1 (long), got {action}")
        target_pos = float(act_int)
        idx = self._cursor

        net_log_ret, asset_log_ret, turnover, cost_paid = step_log_return(
            target_position=target_pos,
            prev_position=self._position,
            open_entry=float(self.open_entry[idx]),
            open_exit=float(self.open_exit[idx]),
            rf_daily_log=float(self.rf_daily_log[idx]),
            cost_rate=self.cost_rate,
        )

        if turnover > 0.0:
            self._trade_count += 1
        self._equity *= float(np.exp(net_log_ret))
        self._position = target_pos
        self._cursor += 1

        # Window end is ALWAYS a truncation (never a true terminal state)
        terminated = False
        truncated = self._cursor >= self._end_idx

        next_idx = self._cursor if self._cursor < self.n_rows else self.n_rows - 1
        next_obs = self._obs_at(next_idx, self._position)

        reward = net_log_ret
        if self.vol_penalty > 0.0:
            reward = net_log_ret - self.vol_penalty * (net_log_ret * net_log_ret)

        info: dict[str, Any] = {
            "net_log_ret": net_log_ret,
            "asset_log_ret": asset_log_ret,
            "rf_daily_log": float(self.rf_daily_log[idx]),
            "turnover": turnover,
            "cost_paid": cost_paid,
            "equity": self._equity,
            "position": self._position,
            "trade_count": self._trade_count,
        }
        return next_obs, float(reward), terminated, truncated, info


def simulate_positions(
    df: pd.DataFrame,
    positions: FloatArray,
    cost_bps: float = BASE_COST_BPS,
    initial_position: float = 0.0,
) -> SimulationResult:
    """Unified accounting engine for any deterministic sequence of target positions in [0, 1]."""
    n = len(df)
    pos = np.asarray(positions, dtype=np.float64)
    if pos.shape != (n,):
        raise ValueError(f"Expected positions of shape ({n},), got {pos.shape}")

    open_entry = df["open_entry"].to_numpy(dtype=np.float64)
    open_exit = df["open_exit"].to_numpy(dtype=np.float64)
    rf_logs = df["rf_daily_log"].to_numpy(dtype=np.float64)
    cost_rate = bps_to_rate(cost_bps)

    step_rets = np.empty(n, dtype=np.float64)
    asset_rets = np.empty(n, dtype=np.float64)
    turnovers = np.empty(n, dtype=np.float64)
    costs = np.empty(n, dtype=np.float64)
    equity = np.empty(n + 1, dtype=np.float64)
    equity[0] = 1.0

    prev = float(initial_position)
    n_trades = 0
    for i in range(n):
        net_r, asset_r, turn, cost = step_log_return(
            target_position=float(pos[i]),
            prev_position=prev,
            open_entry=float(open_entry[i]),
            open_exit=float(open_exit[i]),
            rf_daily_log=float(rf_logs[i]),
            cost_rate=cost_rate,
        )
        step_rets[i] = net_r
        asset_rets[i] = asset_r
        turnovers[i] = turn
        costs[i] = cost
        equity[i + 1] = equity[i] * float(np.exp(net_r))
        if turn > 1e-12:
            n_trades += 1
        prev = float(pos[i])

    return SimulationResult(
        dates=df["Date"].to_numpy(),
        entry_dates=df["entry_date"].to_numpy(),
        exit_dates=df["exit_date"].to_numpy(),
        positions=pos.copy(),
        step_log_returns=step_rets,
        asset_log_returns=asset_rets,
        rf_daily_logs=rf_logs.copy(),
        turnovers=turnovers,
        costs_paid=costs,
        equity=equity,
        n_trades=n_trades,
        total_cost_paid=float(np.sum(costs)),
        avg_exposure=float(np.mean(pos)),
    )


def evaluate_policy_on_env(
    env: TradingEnv,
    policy_fn: Callable[[FloatArray], int],
) -> SimulationResult:
    """Run one chronological greedy pass through `env` starting flat and return accounting."""
    if env.random_window or env.random_start_position:
        raise ValueError("Evaluation requires random_window=False and random_start_position=False")
    obs, _ = env.reset()
    actions: list[float] = []
    while True:
        a = int(policy_fn(obs))
        obs, _, terminated, truncated, _ = env.step(a)
        actions.append(float(a))
        if terminated or truncated:
            break
    return simulate_positions(env.df, np.asarray(actions, dtype=np.float64), cost_bps=env.cost_bps)
