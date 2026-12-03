"""CartPole-v1 verification benchmark: pure-NumPy Double DQN vs Stable-Baselines3 DQN.

Design Specification (D4, D5, P1):
  - Same pure-NumPy agent code must reach mean return >= 475 over 100 greedy episodes
    on at least 3 of 5 seeds, with all 5 learning curves published.
  - Stable-Baselines3 DQN is run on the identical Gymnasium environment as a
    cross-check only (never a headline number).
  - Run manifest records git commit, config, seeds, package versions, and all curves.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from finrl import __version__
from finrl.agents.dqn import DQNAgent, DQNConfig
from finrl.config import load_paths

SEEDS = (0, 1, 2, 3, 4)
SOLVED_THRESHOLD = 475.0
EVAL_EPISODES_FINAL = 100


def _git_commit(root: Path) -> str:
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return f"{rev}{'-dirty' if dirty else ''}" if rev else "unknown"


def evaluate_policy(
    policy_fn: Callable[[NDArray[np.float64]], int],
    n_episodes: int = EVAL_EPISODES_FINAL,
    seed_offset: int = 10_000,
) -> dict[str, Any]:
    """Evaluate a deterministic greedy policy on CartPole-v1 over `n_episodes`."""
    env = gym.make("CartPole-v1")
    returns: list[float] = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        ep_ret = 0.0
        while True:
            action = policy_fn(np.asarray(obs, dtype=np.float64))
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_ret += float(reward)
            if terminated or truncated:
                break
        returns.append(ep_ret)
    env.close()
    arr = np.asarray(returns, dtype=np.float64)
    return {
        "n_episodes": n_episodes,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def train_numpy_cartpole(
    seed: int,
    total_steps: int = 40_000,
    eval_every: int = 2_000,
    eval_episodes: int = 20,
) -> dict[str, Any]:
    """Train pure-NumPy Double DQN on CartPole-v1 for one seed."""
    cfg = DQNConfig(
        obs_dim=4,
        n_actions=2,
        hidden_dim=64,
        lr=7e-4,
        gamma=0.99,
        batch_size=64,
        buffer_capacity=20_000,
        min_buffer_size=500,
        double_dqn=True,
        loss_type="huber",
        huber_delta=1.0,
        grad_clip_norm=10.0,
        target_update_mode="soft",
        tau=0.008,
        train_freq=1,
        eps_start=1.0,
        eps_end=0.02,
        eps_decay_steps=10_000,
    )
    agent = DQNAgent(cfg, seed=seed)
    env = gym.make("CartPole-v1")

    obs, _ = env.reset(seed=seed)
    obs_arr = np.asarray(obs, dtype=np.float64)
    ep_ret = 0.0
    train_episode_returns: list[float] = []
    eval_curve: list[dict[str, float]] = []

    best_eval_mean = -1.0
    best_weights = agent.get_weights()

    for step in range(1, total_steps + 1):
        eps = agent.current_epsilon()
        action = agent.select_action(obs_arr, epsilon=eps)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_obs_arr = np.asarray(next_obs, dtype=np.float64)
        # Crucial: pass `terminated` ONLY (never `terminated or truncated`)
        agent.observe_and_learn(obs_arr, action, float(reward), next_obs_arr, terminated=terminated)
        ep_ret += float(reward)

        if terminated or truncated:
            train_episode_returns.append(ep_ret)
            obs, _ = env.reset()
            obs_arr = np.asarray(obs, dtype=np.float64)
            ep_ret = 0.0
        else:
            obs_arr = next_obs_arr

        if step % eval_every == 0:
            ev = evaluate_policy(
                lambda s: agent.select_action(s, epsilon=0.0),
                n_episodes=eval_episodes,
                seed_offset=20_000 + seed * 1000,
            )
            eval_curve.append({"step": float(step), "mean_return": ev["mean"]})
            if ev["mean"] >= best_eval_mean:
                best_eval_mean = ev["mean"]
                best_weights = agent.get_weights()

    env.close()

    # Restore best checkpoint and score over 100 greedy episodes
    agent.set_weights(best_weights)
    final_eval = evaluate_policy(
        lambda s: agent.select_action(s, epsilon=0.0),
        n_episodes=EVAL_EPISODES_FINAL,
        seed_offset=50_000 + seed * 1000,
    )
    print(
        f"[NumPy Double DQN] seed={seed} 100-ep mean={final_eval['mean']:.1f} "
        f"(best_ckpt={best_eval_mean:.1f})",
        flush=True,
    )
    return {
        "seed": seed,
        "config": cfg.to_dict(),
        "total_steps": total_steps,
        "train_episodes": len(train_episode_returns),
        "eval_curve": eval_curve,
        "final_eval_100": final_eval,
        "solved": bool(final_eval["mean"] >= SOLVED_THRESHOLD),
    }


def train_sb3_cartpole(
    seed: int,
    total_steps: int = 50_000,
    eval_every: int = 5_000,
    eval_episodes: int = 20,
) -> dict[str, Any]:
    """Run Stable-Baselines3 DQN on CartPole-v1 (CPU, RL-Zoo tuned) as library cross-check."""
    import torch
    from stable_baselines3 import DQN as SB3_DQN

    torch.set_num_threads(1)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    model = SB3_DQN(
        "MlpPolicy",
        env,
        learning_rate=2.3e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=256,
        gradient_steps=128,
        target_update_interval=10,
        exploration_fraction=0.16,
        exploration_final_eps=0.04,
        policy_kwargs={"net_arch": [64, 64]},
        seed=seed,
        device="cpu",
        verbose=0,
    )

    def fast_greedy(s: NDArray[np.float64]) -> int:
        with torch.no_grad():
            t = torch.as_tensor(s, dtype=torch.float32).unsqueeze(0)
            q = model.q_net(t)
            return int(torch.argmax(q, dim=1).item())

    eval_curve: list[dict[str, float]] = []
    best_eval_mean = -1.0
    best_params: dict[str, Any] | None = None

    chunks = total_steps // eval_every
    for i in range(1, chunks + 1):
        model.learn(total_timesteps=eval_every, reset_num_timesteps=False, progress_bar=False)
        ev = evaluate_policy(
            fast_greedy,
            n_episodes=eval_episodes,
            seed_offset=30_000 + seed * 1000,
        )
        eval_curve.append({"step": float(i * eval_every), "mean_return": ev["mean"]})
        if ev["mean"] >= best_eval_mean:
            best_eval_mean = ev["mean"]
            best_params = {k: v.clone() for k, v in model.policy.state_dict().items()}

    if best_params is not None:
        model.policy.load_state_dict(best_params)

    final_eval = evaluate_policy(
        fast_greedy,
        n_episodes=EVAL_EPISODES_FINAL,
        seed_offset=50_000 + seed * 1000,
    )
    env.close()
    print(
        f"[SB3 DQN]          seed={seed} 100-ep mean={final_eval['mean']:.1f} "
        f"(best_ckpt={best_eval_mean:.1f})",
        flush=True,
    )
    return {
        "seed": seed,
        "total_steps": total_steps,
        "eval_curve": eval_curve,
        "final_eval_100": final_eval,
        "solved": bool(final_eval["mean"] >= SOLVED_THRESHOLD),
    }


def _plot_curves(
    numpy_runs: list[dict[str, Any]],
    sb3_runs: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    for run in numpy_runs:
        xs = [p["step"] for p in run["eval_curve"]]
        ys = [p["mean_return"] for p in run["eval_curve"]]
        axes[0].plot(
            xs,
            ys,
            marker="o",
            markersize=3,
            linewidth=1.7,
            label=f"seed {run['seed']} (100-ep: {run['final_eval_100']['mean']:.1f})",
        )
    axes[0].axhline(SOLVED_THRESHOLD, color="black", linestyle="--", linewidth=1.2, label="475 bar")
    axes[0].set_title("From-Scratch NumPy Double DQN (5 seeds)")
    axes[0].set_xlabel("Environment steps")
    axes[0].set_ylabel("Greedy mean return (20-ep checkpoints)")
    axes[0].set_ylim(0, 520)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    for run in sb3_runs:
        xs = [p["step"] for p in run["eval_curve"]]
        ys = [p["mean_return"] for p in run["eval_curve"]]
        axes[1].plot(
            xs,
            ys,
            marker="s",
            markersize=3,
            linewidth=1.7,
            label=f"seed {run['seed']} (100-ep: {run['final_eval_100']['mean']:.1f})",
        )
    axes[1].axhline(SOLVED_THRESHOLD, color="black", linestyle="--", linewidth=1.2, label="475 bar")
    axes[1].set_title("Stable-Baselines3 DQN Cross-Check (5 seeds)")
    axes[1].set_xlabel("Environment steps")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.suptitle("Phase 1 Verification: CartPole-v1 Learning Curves", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_cartpole_benchmark(
    seeds: tuple[int, ...] = SEEDS,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full 5-seed NumPy Double DQN + SB3 cross-check and save manifest + plot."""
    from concurrent.futures import ProcessPoolExecutor

    import stable_baselines3
    import torch

    paths = load_paths()
    target_dir = out_dir or (paths.runs_dir / "p1")
    target_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=min(5, len(seeds))) as pool:
        numpy_runs = list(pool.map(train_numpy_cartpole, seeds))
        sb3_runs = list(pool.map(train_sb3_cartpole, seeds))

    numpy_solved = sum(1 for r in numpy_runs if r["solved"])
    sb3_solved = sum(1 for r in sb3_runs if r["solved"])
    numpy_means = [r["final_eval_100"]["mean"] for r in numpy_runs]
    sb3_means = [r["final_eval_100"]["mean"] for r in sb3_runs]

    plot_path = target_dir / "cartpole_curves.png"
    _plot_curves(numpy_runs, sb3_runs, plot_path)

    result: dict[str, Any] = {
        "manifest": {
            "phase": "P1",
            "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_commit(paths.root),
            "package_version": __version__,
            "python": sys.version.split()[0],
            "packages": {
                "numpy": np.__version__,
                "gymnasium": gym.__version__,
                "torch": torch.__version__,
                "stable_baselines3": stable_baselines3.__version__,
            },
            "seeds": list(seeds),
            "solved_threshold": SOLVED_THRESHOLD,
            "eval_episodes_final": EVAL_EPISODES_FINAL,
        },
        "summary": {
            "numpy_ddqn_solved_seeds": numpy_solved,
            "numpy_ddqn_total_seeds": len(seeds),
            "numpy_ddqn_mean_across_seeds": float(np.mean(numpy_means)),
            "numpy_ddqn_min_seed": float(np.min(numpy_means)),
            "numpy_ddqn_max_seed": float(np.max(numpy_means)),
            "numpy_ddqn_criterion_passed": bool(numpy_solved >= 3),
            "sb3_dqn_solved_seeds": sb3_solved,
            "sb3_dqn_mean_across_seeds": float(np.mean(sb3_means)),
        },
        "numpy_ddqn_runs": numpy_runs,
        "sb3_dqn_runs": sb3_runs,
        "plot_path": str(plot_path),
    }

    out_json = target_dir / "cartpole_benchmark.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["written_to"] = str(out_json)
    return result


if __name__ == "__main__":
    res = run_cartpole_benchmark()
    s = res["summary"]
    print(
        f"NumPy Double DQN: {s['numpy_ddqn_solved_seeds']}/{s['numpy_ddqn_total_seeds']} solved "
        f"(mean={s['numpy_ddqn_mean_across_seeds']:.1f}, "
        f"range=[{s['numpy_ddqn_min_seed']:.1f}, {s['numpy_ddqn_max_seed']:.1f}])"
    )
    print(
        f"SB3 DQN cross-check: {s['sb3_dqn_solved_seeds']}/{s['numpy_ddqn_total_seeds']} solved "
        f"(mean={s['sb3_dqn_mean_across_seeds']:.1f})"
    )
    print(f"Saved: {res['written_to']} and {res['plot_path']}")
