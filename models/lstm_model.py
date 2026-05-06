"""
lstm_model.py
─────────────
LSTM implemented in pure numpy (no TensorFlow/PyTorch required).
Architecture: 1 LSTM layer → dense output layer.
Trained with Backpropagation Through Time (BPTT) using Adam optimiser.

In production with `pip install tensorflow` or `pip install torch`, replace
the NumpyLSTM class body with:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    model = Sequential([LSTM(64, input_shape=(lookback,1)), Dense(1)])
    model.compile(optimizer='adam', loss='mse')
The interface (fit / predict) is kept identical.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pickle
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs"
MODEL_DIR.mkdir(exist_ok=True)

LOOKBACK = 12   # weeks of history used as input to LSTM


# ─── LSTM cell (vanilla, single layer) ────────────────────────────────────────

class LSTMCell:
    """Minimal LSTM cell: forward pass + BPTT."""

    def __init__(self, input_size: int, hidden_size: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        scale = 0.1

        # Combined weight matrices [Wf, Wi, Wg, Wo]
        self.Wf = rng.normal(0, scale, (hidden_size, input_size + hidden_size))
        self.bf = np.zeros((hidden_size, 1))
        self.Wi = rng.normal(0, scale, (hidden_size, input_size + hidden_size))
        self.bi = np.zeros((hidden_size, 1))
        self.Wg = rng.normal(0, scale, (hidden_size, input_size + hidden_size))
        self.bg = np.zeros((hidden_size, 1))
        self.Wo = rng.normal(0, scale, (hidden_size, input_size + hidden_size))
        self.bo = np.zeros((hidden_size, 1))

        self.hidden_size = hidden_size
        self.input_size  = input_size

        # Adam state
        self._init_adam()

    def _init_adam(self):
        keys = ["Wf","bf","Wi","bi","Wg","bg","Wo","bo"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in keys}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in keys}
        self.t_adam = 0

    @staticmethod
    def _sigmoid(x):
        return np.where(x >= 0, 1 / (1 + np.exp(-np.clip(x, -500, 500))),
                        np.exp(np.clip(x, -500, 500)) / (1 + np.exp(np.clip(x, -500, 500))))

    @staticmethod
    def _tanh(x):
        return np.tanh(np.clip(x, -20, 20))

    def forward(self, x_seq: np.ndarray):
        """
        x_seq: (T, input_size)
        Returns: h_seq (T, hidden_size), cache for BPTT
        """
        T = len(x_seq)
        H = self.hidden_size
        hs = np.zeros((T + 1, H))
        cs = np.zeros((T + 1, H))
        cache = []

        for t in range(T):
            x_t = x_seq[t].reshape(-1, 1)
            h_t = hs[t].reshape(-1, 1)
            c_t = cs[t].reshape(-1, 1)

            xh = np.vstack([x_t, h_t])
            f  = self._sigmoid(self.Wf @ xh + self.bf)
            i  = self._sigmoid(self.Wi @ xh + self.bi)
            g  = self._tanh(self.Wg @ xh + self.bg)
            o  = self._sigmoid(self.Wo @ xh + self.bo)
            c_new = f * c_t + i * g
            h_new = o * self._tanh(c_new)

            hs[t + 1] = h_new.ravel()
            cs[t + 1] = c_new.ravel()
            cache.append((x_t, h_t, c_t, f, i, g, o, c_new))

        return hs[1:], cs[1:], cache

    def backward(self, x_seq, hs, cs, cache, dL_dh_last: np.ndarray):
        """Simple last-step BPTT."""
        grads = {k: np.zeros_like(getattr(self, k))
                 for k in ["Wf","bf","Wi","bi","Wg","bg","Wo","bo"]}

        dh = dL_dh_last.reshape(-1, 1)
        dc = np.zeros_like(dh)

        for t in reversed(range(len(cache))):
            x_t, h_t, c_t, f, i, g, o, c_new = cache[t]
            xh = np.vstack([x_t, h_t])

            tanh_c = self._tanh(c_new)
            do = dh * tanh_c
            dc_step = dh * o * (1 - tanh_c ** 2) + dc

            df = dc_step * c_t
            di = dc_step * g
            dg = dc_step * i
            dc = dc_step * f

            d_pre_f = df * f * (1 - f)
            d_pre_i = di * i * (1 - i)
            d_pre_g = dg * (1 - g ** 2)
            d_pre_o = do * o * (1 - o)

            grads["Wf"] += d_pre_f @ xh.T
            grads["bf"] += d_pre_f
            grads["Wi"] += d_pre_i @ xh.T
            grads["bi"] += d_pre_i
            grads["Wg"] += d_pre_g @ xh.T
            grads["bg"] += d_pre_g
            grads["Wo"] += d_pre_o @ xh.T
            grads["bo"] += d_pre_o

            # Clip to avoid exploding gradients
            for k in grads:
                grads[k] = np.clip(grads[k], -5, 5)

        return grads

    def adam_update(self, grads: dict, lr: float = 1e-3,
                    beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.t_adam += 1
        for k, g in grads.items():
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * g ** 2
            m_hat = self.m[k] / (1 - beta1 ** self.t_adam)
            v_hat = self.v[k] / (1 - beta2 ** self.t_adam)
            param = getattr(self, k)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)


# ─── LSTM regressor ───────────────────────────────────────────────────────────

class LSTMRegressor:
    """
    Single-layer LSTM → Dense(1) trained with Adam + BPTT.
    Input  : (lookback, 1) normalised sales window
    Output : next-step prediction (scalar)
    """

    def __init__(self, hidden_size: int = 16, lookback: int = LOOKBACK,
                 n_epochs: int = 10, lr: float = 5e-3, seed: int = 42):
        self.hidden_size = hidden_size
        self.lookback    = lookback
        self.n_epochs    = n_epochs
        self.lr          = lr
        rng = np.random.default_rng(seed)
        self.lstm        = LSTMCell(1, hidden_size, seed=seed)
        self.Wy          = rng.normal(0, 0.1, (1, hidden_size))
        self.by          = np.zeros((1, 1))
        # Adam for dense layer
        self.mWy = np.zeros_like(self.Wy)
        self.vWy = np.zeros_like(self.Wy)
        self.mby = np.zeros_like(self.by)
        self.vby = np.zeros_like(self.by)

    def _make_sequences(self, y_norm: np.ndarray):
        X, Y = [], []
        for i in range(len(y_norm) - self.lookback):
            X.append(y_norm[i: i + self.lookback].reshape(-1, 1))
            Y.append(y_norm[i + self.lookback])
        return X, np.array(Y)

    def fit(self, y: np.ndarray):
        self.y_mean_ = np.mean(y)
        self.y_std_  = np.std(y) + 1e-8
        y_norm = (y - self.y_mean_) / self.y_std_

        X, Y = self._make_sequences(y_norm)
        if not X:
            return self

        for epoch in range(self.n_epochs):
            total_loss = 0
            for x_seq, y_t in zip(X, Y):
                hs, cs, cache = self.lstm.forward(x_seq)
                h_last = hs[-1].reshape(-1, 1)
                y_pred = (self.Wy @ h_last + self.by).ravel()[0]
                loss   = (y_pred - y_t) ** 2
                total_loss += loss

                # Backprop through dense layer
                dL_dy  = 2 * (y_pred - y_t)
                dL_dWy = dL_dy * h_last.T
                dL_dby = np.array([[dL_dy]])
                dL_dh  = (self.Wy.T * dL_dy).ravel()

                # Backprop through LSTM
                grads = self.lstm.backward(x_seq, hs, cs, cache, dL_dh)
                self.lstm.adam_update(grads, lr=self.lr)

                # Adam update for dense
                t = self.lstm.t_adam
                beta1, beta2, eps = 0.9, 0.999, 1e-8
                self.mWy = beta1 * self.mWy + (1 - beta1) * dL_dWy
                self.vWy = beta2 * self.vWy + (1 - beta2) * dL_dWy ** 2
                self.mby = beta1 * self.mby + (1 - beta1) * dL_dby
                self.vby = beta2 * self.vby + (1 - beta2) * dL_dby ** 2
                self.Wy -= self.lr * (self.mWy / (1 - beta1 ** t)) / (np.sqrt(self.vWy / (1 - beta2 ** t)) + eps)
                self.by -= self.lr * (self.mby / (1 - beta1 ** t)) / (np.sqrt(self.vby / (1 - beta2 ** t)) + eps)

        self._last_window = y_norm[-self.lookback:]
        return self

    def predict(self, steps: int = 8) -> np.ndarray:
        window = self._last_window.copy().tolist()
        preds  = []
        for _ in range(steps):
            x_seq = np.array(window[-self.lookback:]).reshape(-1, 1)
            hs, _, _ = self.lstm.forward(x_seq)
            h_last = hs[-1].reshape(-1, 1)
            y_hat  = float((self.Wy @ h_last + self.by).ravel()[0])
            preds.append(y_hat)
            window.append(y_hat)
        preds_orig = np.array(preds) * self.y_std_ + self.y_mean_
        return np.maximum(preds_orig, 0)


class LSTMModel:
    """Per-state LSTM wrapper."""

    def __init__(self):
        self.model       = LSTMRegressor()
        self.state_name_ = ""

    def fit(self, series: pd.Series, state_name: str = ""):
        self.state_name_ = state_name
        self.model.fit(series.values.astype(float))
        return self

    def predict(self, steps: int = 8) -> np.ndarray:
        return self.model.predict(steps=steps)

    def save(self):
        path = MODEL_DIR / f"lstm_{self.state_name_.replace(' ', '_')}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, state_name: str):
        path = MODEL_DIR / f"lstm_{state_name.replace(' ', '_')}.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)


class LSTMTrainer:
    """Train one LSTM per state."""

    def __init__(self):
        self.models  = {}
        self.metrics = {}

    def train_all(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        states = train_df["State"].unique()
        print(f"[LSTM] Training {len(states)} state models ...")

        for i, state in enumerate(states):
            tr  = train_df[train_df["State"] == state].sort_values("Date")["sales"]
            vl  = val_df[val_df["State"] == state].sort_values("Date")["sales"].values

            model = LSTMModel()
            model.fit(tr, state_name=state)

            preds  = model.predict(steps=len(vl))
            mae    = float(np.mean(np.abs(preds - vl)))
            rmse   = float(np.sqrt(np.mean((preds - vl) ** 2)))
            mape   = float(np.mean(np.abs((preds - vl) / (vl + 1e-8))) * 100)

            self.models[state]  = model
            self.metrics[state] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(states)} done")

        avg_mae = np.mean([v["MAE"] for v in self.metrics.values()])
        print(f"[LSTM] Avg MAE across states: {avg_mae:,.0f}")
        return self

    def forecast(self, state: str, steps: int = 8) -> np.ndarray:
        return self.models[state].predict(steps=steps)

    def save_all(self):
        for m in self.models.values():
            m.save()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.preprocessing import prepare_data

    train, val, _ = prepare_data()
    trainer = LSTMTrainer()
    trainer.train_all(train, val)
    print("Sample forecast (New York):", trainer.forecast("New York", 8).round(0))
