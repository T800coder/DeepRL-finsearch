"""
lstm_benchmark.py -- From-scratch NumPy LSTM (manual forward + full BPTT + Adam),
predicting next-day return from a rolling T-day window of technical features.
"""

import numpy as np

rng = np.random.default_rng(2024)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMNet:
    def __init__(self, in_dim, hidden, lr=2e-3):
        self.D, self.H = in_dim, hidden
        limit = np.sqrt(6.0 / (in_dim + hidden + 4 * hidden))
        self.Wz = rng.uniform(-limit, limit, size=(in_dim + hidden, 4 * hidden))
        self.bz = np.zeros(4 * hidden)
        self.bz[hidden:2 * hidden] = 1.0
        limit_y = np.sqrt(6.0 / (hidden + 1))
        self.Wy = rng.uniform(-limit_y, limit_y, size=(hidden, 1))
        self.by = np.zeros(1)
        self.names = ["Wz", "bz", "Wy", "by"]
        self.m = {n: np.zeros_like(getattr(self, n)) for n in self.names}
        self.v = {n: np.zeros_like(getattr(self, n)) for n in self.names}
        self.t = 0
        self.lr, self.beta1, self.beta2, self.eps = lr, 0.9, 0.999, 1e-8

    def forward(self, X):
        B, T, D = X.shape
        H = self.H
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        cache = {"X": X, "steps": []}
        for t in range(T):
            x_t = X[:, t, :]
            concat = np.concatenate([h, x_t], axis=1)
            za = concat @ self.Wz + self.bz
            i_t = sigmoid(za[:, 0:H])
            f_t = sigmoid(za[:, H:2 * H])
            o_t = sigmoid(za[:, 2 * H:3 * H])
            g_t = np.tanh(za[:, 3 * H:4 * H])
            c_prev = c
            c = f_t * c_prev + i_t * g_t
            h = o_t * np.tanh(c)
            cache["steps"].append({"concat": concat, "i": i_t, "f": f_t, "o": o_t, "g": g_t,
                                    "c_prev": c_prev, "c": c, "h": h})
        y_pred = h @ self.Wy + self.by
        cache["h_final"] = h
        return y_pred, cache

    def backward(self, cache, y_pred, y_true):
        B, T, D = cache["X"].shape
        H = self.H
        dy = 2 * (y_pred - y_true) / B
        dWy = cache["h_final"].T @ dy
        dby = dy.sum(axis=0)
        dh = dy @ self.Wy.T
        dc = np.zeros((B, H))
        dWz = np.zeros_like(self.Wz)
        dbz = np.zeros_like(self.bz)

        for t in reversed(range(T)):
            s = cache["steps"][t]
            i_t, f_t, o_t, g_t = s["i"], s["f"], s["o"], s["g"]
            c_prev, c_t, concat = s["c_prev"], s["c"], s["concat"]
            tanh_c = np.tanh(c_t)
            do = dh * tanh_c
            do_raw = do * o_t * (1 - o_t)
            dc = dc + dh * o_t * (1 - tanh_c ** 2)
            df = dc * c_prev
            df_raw = df * f_t * (1 - f_t)
            di = dc * g_t
            di_raw = di * i_t * (1 - i_t)
            dg = dc * i_t
            dg_raw = dg * (1 - g_t ** 2)
            dza = np.concatenate([di_raw, df_raw, do_raw, dg_raw], axis=1)
            dWz += concat.T @ dza
            dbz += dza.sum(axis=0)
            dconcat = dza @ self.Wz.T
            dh = dconcat[:, :H]
            dc = dc * f_t

        grads = {"Wz": dWz, "bz": dbz, "Wy": dWy, "by": dby}
        self.t += 1
        for n in self.names:
            g = grads[n]
            self.m[n] = self.beta1 * self.m[n] + (1 - self.beta1) * g
            self.v[n] = self.beta2 * self.v[n] + (1 - self.beta2) * (g ** 2)
            mhat = self.m[n] / (1 - self.beta1 ** self.t)
            vhat = self.v[n] / (1 - self.beta2 ** self.t)
            update = self.lr * mhat / (np.sqrt(vhat) + self.eps)
            setattr(self, n, getattr(self, n) - update)


def make_windows(features, targets, T=20):
    N, D = features.shape
    X, y = [], []
    for i in range(T, N):
        X.append(features[i - T:i])
        y.append(targets[i])
    return np.array(X), np.array(y).reshape(-1, 1)


def train_lstm(X_train, y_train, hidden=16, epochs=12, batch_size=64, lr=2e-3, verbose=True):
    net = LSTMNet(in_dim=X_train.shape[2], hidden=hidden, lr=lr)
    n = X_train.shape[0]
    for ep in range(epochs):
        idx = rng.permutation(n)
        total_loss, n_batches = 0.0, 0
        for start in range(0, n, batch_size):
            batch_idx = idx[start:start + batch_size]
            if len(batch_idx) < 2:
                continue
            xb, yb = X_train[batch_idx], y_train[batch_idx]
            y_pred, cache = net.forward(xb)
            loss = np.mean((y_pred - yb) ** 2)
            net.backward(cache, y_pred, yb)
            total_loss += loss
            n_batches += 1
        if verbose and (ep + 1) % 2 == 0:
            print(f"  LSTM epoch {ep+1:3d} | avg MSE = {total_loss / n_batches:.6f}")
    return net


def predict_lstm(net, X, batch_size=256):
    preds = []
    for start in range(0, len(X), batch_size):
        xb = X[start:start + batch_size]
        y_pred, _ = net.forward(xb)
        preds.append(y_pred)
    return np.concatenate(preds, axis=0).flatten()
