"""
dqn_trader.py -- Same from-scratch NumPy DQN architecture as the Midterm pendulum
agent (manual forward/backward pass + Adam, experience replay, target network,
epsilon-greedy), adapted for the NIFTY100 trading environment.
"""

import numpy as np
from collections import deque
import random

rng = np.random.default_rng(123)
random.seed(123)


class QNetwork:
    def __init__(self, in_dim, hidden, out_dim, lr=1e-3):
        def init(fan_in, fan_out):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out))

        self.W1, self.b1 = init(in_dim, hidden), np.zeros(hidden)
        self.W2, self.b2 = init(hidden, hidden), np.zeros(hidden)
        self.W3, self.b3 = init(hidden, out_dim), np.zeros(out_dim)
        self.names = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {n: np.zeros_like(getattr(self, n)) for n in self.names}
        self.v = {n: np.zeros_like(getattr(self, n)) for n in self.names}
        self.t = 0
        self.lr, self.beta1, self.beta2, self.eps = lr, 0.9, 0.999, 1e-8

    def forward(self, x):
        z1 = x @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.tanh(z2)
        z3 = a2 @ self.W3 + self.b3
        return z3, (x, z1, a1, z2, a2, z3)

    def backward(self, cache, dOut):
        x, z1, a1, z2, a2, z3 = cache
        batch = x.shape[0]
        dW3 = a2.T @ dOut / batch
        db3 = dOut.mean(axis=0)
        da2 = dOut @ self.W3.T
        dz2 = da2 * (1 - a2 ** 2)
        dW2 = a1.T @ dz2 / batch
        db2 = dz2.mean(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (1 - a1 ** 2)
        dW1 = x.T @ dz1 / batch
        db1 = dz1.mean(axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        self.t += 1
        for n in self.names:
            g = grads[n]
            self.m[n] = self.beta1 * self.m[n] + (1 - self.beta1) * g
            self.v[n] = self.beta2 * self.v[n] + (1 - self.beta2) * (g ** 2)
            mhat = self.m[n] / (1 - self.beta1 ** self.t)
            vhat = self.v[n] / (1 - self.beta2 ** self.t)
            update = self.lr * mhat / (np.sqrt(vhat) + self.eps)
            setattr(self, n, getattr(self, n) - update)

    def copy_from(self, other):
        for n in other.names:
            setattr(self, n, getattr(other, n).copy())


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, *args):
        self.buf.append(args)

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, done = map(np.array, zip(*batch))
        return s, a, r, s2, done

    def __len__(self):
        return len(self.buf)


def train_dqn_trader(env, num_episodes=150, gamma=0.99, batch_size=64, lr=1e-3,
                      buffer_capacity=20000, target_update_every=500,
                      eps_start=1.0, eps_end=0.05, eps_decay_episodes=110,
                      hidden=64, verbose=True):
    q_net = QNetwork(env.obs_dim, hidden, env.n_actions, lr=lr)
    target_net = QNetwork(env.obs_dim, hidden, env.n_actions, lr=lr)
    target_net.copy_from(q_net)
    buffer = ReplayBuffer(buffer_capacity)
    episode_returns = []
    global_step = 0

    for ep in range(num_episodes):
        obs = env.reset()
        eps = eps_end + (eps_start - eps_end) * max(0, 1 - ep / eps_decay_episodes)
        done = False
        while not done:
            if rng.random() < eps:
                a = rng.integers(0, env.n_actions)
            else:
                q_vals, _ = q_net.forward(obs[None, :])
                a = int(np.argmax(q_vals[0]))

            next_obs, r, done, info = env.step(a)
            store_next = next_obs if next_obs is not None else np.zeros_like(obs)
            buffer.push(obs, a, r, store_next, float(done))
            obs = store_next
            global_step += 1

            if len(buffer) >= batch_size:
                bs, ba, br, bs2, bdone = buffer.sample(batch_size)
                q_next, _ = target_net.forward(bs2)
                max_q_next = q_next.max(axis=1)
                target = br + gamma * max_q_next * (1 - bdone)
                q_pred, cache = q_net.forward(bs)
                q_pred_taken = q_pred[np.arange(batch_size), ba]
                td_error = q_pred_taken - target
                dOut = np.zeros_like(q_pred)
                dOut[np.arange(batch_size), ba] = 2 * td_error
                q_net.backward(cache, dOut)

            if global_step % target_update_every == 0:
                target_net.copy_from(q_net)

        episode_returns.append(env.portfolio_value)
        if verbose and (ep + 1) % 10 == 0:
            avg10 = np.mean(episode_returns[-10:])
            print(f"Episode {ep+1:4d} | eps={eps:.3f} | "
                  f"final portfolio value={env.portfolio_value:.4f} | avg10={avg10:.4f}")

    return q_net, episode_returns


def greedy_policy(q_net):
    def policy_fn(obs):
        q_vals, _ = q_net.forward(obs[None, :])
        return int(np.argmax(q_vals[0]))
    return policy_fn
