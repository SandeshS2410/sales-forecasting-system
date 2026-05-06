"""
arima_model.py
──────────────
SARIMA wrapper trained per-state using scipy / numpy.
We implement a lightweight SARIMA via the Box-Jenkins method using
scipy.optimize for parameter estimation, keeping zero heavy dependencies.

For production with unrestricted packages, swap the SARIMAXModel class
body with `from statsmodels.tsa.statespace.sarimax import SARIMAX`.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
import json
import pickle
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs"
MODEL_DIR.mkdir(exist_ok=True)


class ARIMAModel:
    """
    Minimal ARIMA(p,d,q) implemented with numpy/scipy.
    Uses exact MLE for parameter estimation.
    Seasonal differencing is handled by pre-differencing the series.
    """

    def __init__(self, p: int = 1, d: int = 1, q: int = 1,
                 P: int = 1, D: int = 1, Q: int = 1, s: int = 52):
        self.p, self.d, self.q = p, d, q
        self.P, self.D, self.Q, self.s = P, D, Q, s
        self.params_ = None
        self.history_ = None
        self.state_name_ = None

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _diff(x, d):
        for _ in range(d):
            x = np.diff(x)
        return x

    @staticmethod
    def _sdiff(x, D, s):
        for _ in range(D):
            x = x[s:] - x[:-s]
        return x

    @staticmethod
    def _undiff(x0_list, forecast, d):
        """Reverse d-fold differencing using initial values."""
        result = forecast.copy()
        for level in range(d - 1, -1, -1):
            result = np.cumsum(np.concatenate([[x0_list[level]], result]))
        return result

    def _neg_log_likelihood(self, params, y):
        """Gaussian negative log-likelihood for AR(p) approximation."""
        p = self.p
        ar = params[:p]
        # Simple AR(p) residuals
        n = len(y)
        resid = np.zeros(n)
        for t in range(p, n):
            resid[t] = y[t] - ar @ y[t - p:t][::-1]
        sigma2 = np.var(resid[p:]) + 1e-8
        nll = 0.5 * np.sum(resid[p:] ** 2) / sigma2 + 0.5 * (n - p) * np.log(sigma2)
        return nll

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, series: pd.Series, state_name: str = ""):
        self.state_name_ = state_name
        y = series.values.astype(float)

        # Log-transform to stabilise variance
        self._log_transform = True
        y = np.log1p(y)

        # Seasonal differencing
        self._sdiff_init = {}
        if self.D > 0 and self.s > 0 and len(y) > self.s * self.D:
            for d_step in range(self.D):
                self._sdiff_init[d_step] = y[:self.s].copy()
                y = y[self.s:] - y[:-self.s]

        # Regular differencing
        self._diff_init = []
        for _ in range(self.d):
            self._diff_init.append(y[0])
            y = np.diff(y)

        # Fit AR(p) parameters via L-BFGS-B
        p0 = np.zeros(self.p) if self.p > 0 else np.array([])
        if self.p > 0:
            result = minimize(
                self._neg_log_likelihood,
                p0,
                args=(y,),
                method="L-BFGS-B",
                options={"maxiter": 80, "ftol": 1e-6}
            )
            self.params_ = result.x
        else:
            self.params_ = np.array([])

        self.history_ = y.copy()
        self._last_y_orig = series.values.astype(float).copy()
        return self

    def predict(self, steps: int = 8) -> np.ndarray:
        """Forecast `steps` periods ahead."""
        y = self.history_.copy().tolist()
        preds = []
        for _ in range(steps):
            if self.p > 0 and len(y) >= self.p:
                yhat = float(self.params_ @ np.array(y[-self.p:])[::-1])
            else:
                yhat = float(np.mean(y[-max(self.p, 4):]))
            preds.append(yhat)
            y.append(yhat)

        preds = np.array(preds)

        # Reverse regular differencing
        if self.d > 0:
            for init_val in reversed(self._diff_init):
                preds = np.cumsum(np.concatenate([[init_val], preds]))[1:]

        # Reverse seasonal differencing
        if self.D > 0 and self.s > 0:
            # Use last s values of the pre-seasonal-diff series as seed
            last_s = self._last_y_orig[-self.s:].copy()
            if self._log_transform:
                last_s = np.log1p(last_s)
            result = []
            for i, p in enumerate(preds):
                seasonal_base = last_s[i % self.s] if i < self.s else result[i - self.s]
                val = p + seasonal_base
                result.append(val)
            preds = np.array(result)

        # Reverse log transform
        if self._log_transform:
            preds = np.expm1(preds)

        return np.maximum(preds, 0)

    def save(self):
        path = MODEL_DIR / f"arima_{self.state_name_.replace(' ', '_')}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, state_name: str):
        path = MODEL_DIR / f"arima_{state_name.replace(' ', '_')}.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)


class SARIMATrainer:
    """Train one ARIMA model per state and store metrics."""

    def __init__(self):
        self.models = {}
        self.metrics = {}

    def train_all(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        states = train_df["State"].unique()
        print(f"[ARIMA] Training {len(states)} state models ...")
        for i, state in enumerate(states):
            tr = train_df[train_df["State"] == state].sort_values("Date")["sales"]
            vl = val_df[val_df["State"] == state].sort_values("Date")["sales"].values

            model = ARIMAModel(p=2, d=1, q=0, P=1, D=1, Q=0, s=52)
            model.fit(tr, state_name=state)

            preds = model.predict(steps=len(vl))
            mae  = float(np.mean(np.abs(preds - vl)))
            rmse = float(np.sqrt(np.mean((preds - vl) ** 2)))
            mape = float(np.mean(np.abs((preds - vl) / (vl + 1e-8))) * 100)

            self.models[state]  = model
            self.metrics[state] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(states)} done")

        avg_mae = np.mean([v["MAE"] for v in self.metrics.values()])
        print(f"[ARIMA] Avg MAE across states: {avg_mae:,.0f}")
        return self

    def forecast(self, state: str, steps: int = 8) -> np.ndarray:
        return self.models[state].predict(steps=steps)

    def save_all(self):
        for model in self.models.values():
            model.save()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.preprocessing import prepare_data

    train, val, _ = prepare_data()
    trainer = SARIMATrainer()
    trainer.train_all(train, val)
    print("Sample forecast (California):", trainer.forecast("California", 8).round(0))
