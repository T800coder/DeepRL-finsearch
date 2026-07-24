"""
DQN for the Inverted Pendulum Stabilization Problem
FinSearch 2026 -- Midterm Deliverable
Team: Ishitva Yadav, Piyush Sharma, Deeptanshu Raut
This script implements:
  1) A physics-based inverted pendulum environment (single link, torque-limited),
     matching the classic formulation used in the DDPG example referenced in
     the project brief, but restricted to TWO DISCRETE ACTIONS
     (apply +max_torque i.e. "swing right", or -max_torque i.e. "swing left"),
     since DQN (unlike DDPG) requires a discrete action space.
  2) A Deep Q-Network implemented from scratch in NumPy (2 hidden layers,
     tanh activations, Adam optimizer, experience replay, target network,
     epsilon-greedy exploration).
  3) A training loop that logs per-episode reward so learning progress can
     be plotted and reported.
No external ML frameworks are used (pure NumPy) so the mechanics of DQN are
fully transparent for the write-up.
"""
import numpy as np
import json
from collections import deque
import random
rng = np.random.default_rng(42)
random.seed(42)
# ----------------------------------------------------------------------
# 1. Environment: Torque-limited Inverted Pendulum
# ----------------------------------------------------------------------
class InvertedPendulumEnv:
    """
    State (internal):  theta   - angle from upright (0 = balanced upright)
                        theta_dot - angular velocity
    Observation (given to agent): [cos(theta), sin(theta), theta_dot]
        (avoids the -pi/pi discontinuity of a raw angle)
    Action (discrete): 0 -> apply -max_torque ("swing left")
                        1 -> apply +max_torque ("swing right")
    Reward: negative quadratic cost on angle, angular velocity and torque
            (standard control cost -> agent must minimise cost / maximise reward)
    """
    def __init__(self, g=9.8, m=1.0, l=1.0, max_torque=2.0,
                 max_speed=8.0, dt=0.05, max_steps=200):
        self.g = g
        self.m = m
        self.l = l
        self.max_torque = max_torque
        self.max_speed = max_speed
        self.dt = dt
        self.max_steps = max_steps
        self.n_actions = 2
        self.obs_dim = 3
        self.theta = 0.0
        self.theta_dot = 0.0
        self.steps = 0
    def reset(self):
        # Start near the upright position with a small random perturbation
        # (stabilization task, as specified in the project brief)
        self.theta = rng.uniform(-0.4, 0.4)
        self.theta_dot = rng.uniform(-1.0, 1.0)
        self.steps = 0
        return self._obs()
    def _obs(self):
        return np.array([np.cos(self.theta), np.sin(self.theta), self.theta_dot],
                         dtype=np.float64)
    @staticmethod
    def _angle_normalize(x):
        return ((x + np.pi) % (2 * np.pi)) - np.pi
    def step(self, action):
        assert action in (0, 1)
        u = -self.max_torque if action == 0 else self.max_torque
        g, m, l, dt = self.g, self.m, self.l, self.dt
        theta, theta_dot = self.theta, self.theta_dot
        cost = (self._angle_normalize(theta) ** 2
                + 0.1 * theta_dot ** 2
                + 0.001 * u ** 2)
        reward = -cost
        theta_acc = (3 * g / (2 * l)) * np.sin(theta) + (3.0 / (m * l ** 2)) * u
        theta_dot = theta_dot + theta_acc * dt
        theta_dot = np.clip(theta_dot, -self.max_speed, self.max_speed)
        theta = theta + theta_dot * dt
        self.theta, self.theta_dot = theta, theta_dot
        self.steps += 1
        done = self.steps >= self.max_steps
        return self._obs(), reward, done
# ----------------------------------------------------------------------
# 2. Q-Network: small MLP with manual forward/backward pass + Adam
# ----------------------------------------------------------------------
class QNetwork:
    def __init__(self, in_dim, hidden, out_dim, lr=1e-3):
        def init(fan_in, fan_out):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, size=(fan_in, fan_out))
        self.W1 = init(in_dim, hidden)
        self.b1 = np.zeros(hidden)
        self.W2 = init(hidden, hidden)
        self.b2 = np.zeros(hidden)
        self.W3 = init(hidden, out_dim)
        self.b3 = np.zeros(out_dim)
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.names = ["W1", "b1", "W2", "b2", "W3", "b3"]
        # Adam state
        self.m = {n: np.zeros_like(p) for n, p in zip(self.names, self.params)}
        self.v = {n: np.zeros_like(p) for n, p in zip(self.names, self.params)}
        self.t = 0
        self.lr = lr
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8
    def forward(self, x):
        # x: (batch, in_dim)
        z1 = x @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.tanh(z2)
        z3 = a2 @ self.W3 + self.b3   # linear output = Q-values
        cache = (x, z1, a1, z2, a2, z3)
        return z3, cache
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
        self._adam_step(grads)
    def _adam_step(self, grads):
        self.t += 1
        for n in self.names:
            g = grads[n]
            self.m[n] = self.beta1 * self.m[n] + (1 - self.beta1) * g
            self.v[n] = self.beta2 * self.v[n] + (1 - self.beta2) * (g ** 2)
            mhat = self.m[n] / (1 - self.beta1 ** self.t)
            vhat = self.v[n] / (1 - self.beta2 ** self.t)
            update = self.lr * mhat / (np.sqrt(vhat) + self.eps)
            setattr(self, n, getattr(self, n) - update)
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = (
            self.W1, self.b1, self.W2, self.b2, self.W3, self.b3)
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
    def copy_from(self, other):
        self.W1, self.b1 = other.W1.copy(), other.b1.copy()
        self.W2, self.b2 = other.W2.copy(), other.b2.copy()
        self.W3, self.b3 = other.W3.copy(), other.b3.copy()
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
# ----------------------------------------------------------------------
# 3. Replay Buffer
# ----------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)
    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))
    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, done = map(np.array, zip(*batch))
        return s, a, r, s2, done
    def __len__(self):
        return len(self.buf)
# ----------------------------------------------------------------------
# 4. Training Loop (DQN)
# ----------------------------------------------------------------------
def train(num_episodes=300, gamma=0.98, batch_size=64, lr=1e-3,
          buffer_capacity=10000, target_update_every=300,
          eps_start=1.0, eps_end=0.05, eps_decay_episodes=220):
    env = InvertedPendulumEnv()
    q_net = QNetwork(env.obs_dim, 64, env.n_actions, lr=lr)
    target_net = QNetwork(env.obs_dim, 64, env.n_actions, lr=lr)
    target_net.copy_from(q_net)
    buffer = ReplayBuffer(buffer_capacity)
    episode_rewards = []
    global_step = 0
    for ep in range(num_episodes):
        s = env.reset()
        ep_reward = 0.0
        eps = eps_end + (eps_start - eps_end) * max(0, 1 - ep / eps_decay_episodes)
        for t in range(env.max_steps):
            if rng.random() < eps:
                a = rng.integers(0, env.n_actions)
            else:
                q_vals, _ = q_net.forward(s[None, :])
                a = int(np.argmax(q_vals[0]))
            s2, r, done = env.step(a)
            buffer.push(s, a, r, s2, float(done))
            s = s2
            ep_reward += r
            global_step += 1
            if len(buffer) >= batch_size:
                bs, ba, br, bs2, bdone = buffer.sample(batch_size)
                q_next, _ = target_net.forward(bs2)
                max_q_next = q_next.max(axis=1)
                target = br + gamma * max_q_next * (1 - bdone)
                q_pred, cache = q_net.forward(bs)
                q_pred_taken = q_pred[np.arange(batch_size), ba]
                td_error = q_pred_taken - target      # (batch,)
                dOut = np.zeros_like(q_pred)
                dOut[np.arange(batch_size), ba] = 2 * td_error
                q_net.backward(cache, dOut)
            if global_step % target_update_every == 0:
                target_net.copy_from(q_net)
            if done:
                break
        episode_rewards.append(ep_reward)
        if (ep + 1) % 20 == 0:
            avg_last20 = np.mean(episode_rewards[-20:])
            print(f"Episode {ep+1:4d} | eps={eps:.3f} | "
                  f"reward={ep_reward:8.2f} | avg(last20)={avg_last20:8.2f}")
    return episode_rewards, q_net, env
if __name__ == "__main__":
    rewards, trained_net, env = train(num_episodes=300)
    with open("/home/claude/rl_project/episode_rewards.json", "w") as f:
        json.dump(rewards, f)
    print("\nTraining complete.")
    print("First-20 avg reward :", np.mean(rewards[:20]))
    print("Last-20 avg reward  :", np.mean(rewards[-20:]))
