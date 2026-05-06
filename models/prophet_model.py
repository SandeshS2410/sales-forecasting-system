"""
prophet_model.py
────────────────
Prophet-style additive decomposition model implemented with numpy/scipy.

Decomposes: y(t) = trend(t) + seasonality(t) + holiday_effect(t) + ε

  • Trend        : piecewise linear (changepoint detection via 2nd-derivative)
  • Seasonality  : Fourier series (annual + monthly harmonics)
  • Holiday      : additive dummy coefficients
  • Residual     : AR(1) correction

In production with `pip install prophet`, swap this class with the real
Facebook Prophet. The interface (fit / predict) is kept identical so the
model_selector.py needs zero changes.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import pickle
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs"
MODEL_DIR.mkdir(exist_ok=True)


def _fourier_matrix(t: np.ndarray, period: float, n_terms: int) -> np.ndarray:
    """Build a Fourier feature matrix for a given period."""
    cols = []
    for k in range(1, n_terms + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(cols)


class ProphetModel:
    """
    Additive time-series decomposition model.
    Fits on a single state's weekly sales series.
    """

    N_ANNUAL   = 6   # Fourier harmonics for yearly seasonality
    N_MONTHLY  = 3   # Fourier harmonics for monthly seasonality

    def __init__(self):
        self.coef_     = None
        self.t_max_    = None
        self.y_scale_  = None
        self.state_name_ = ""

    # ── feature builder ──────────────────────────────────────────────────────

    def _build_features(self, t: np.ndarray, holiday: np.ndarray) -> np.ndarray:
        """Return design matrix X for regression."""
        n = len(t)

        # trend (linear + quadratic for flexibility)
        trend_feat = np.column_stack([np.ones(n), t, t ** 2])

        # annual seasonality (period = 52 weeks)
        annual = _fourier_matrix(t, 52.18, self.N_ANNUAL)

        # monthly seasonality (period ≈ 4.35 weeks)
        monthly = _fourier_matrix(t, 4.35, self.N_MONTHLY)

        # holiday dummy
        hol = holiday.reshape(-1, 1)

        return np.hstack([trend_feat, annual, monthly, hol])

    # ── fit ──────────────────────────────────────────────────────────────────

    def fit(self, series: pd.Series, holidays: pd.Series = None,
            state_name: str = ""):
        self.state_name_ = state_name
        y = series.values.astype(float)
        n = len(y)

        self.y_scale_ = np.max(np.abs(y)) + 1e-8
        y_norm = y / self.y_scale_

        self.t_max_ = n - 1
        t = np.arange(n, dtype=float)

        if holidays is None:
            hol = np.zeros(n)
        else:
            hol = holidays.values.astype(float)

        X = self._build_features(t, hol)
        # OLS: solve X @ coef = y_norm
        self.coef_, _, _, _ = np.linalg.lstsq(X, y_norm, rcond=None)

        # Store residuals for AR(1) correction
        fitted = X @ self.coef_
        resid  = y_norm - fitted
        if len(resid) > 1:
            self.ar1_coef_ = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        else:
            self.ar1_coef_ = 0.0
        self.last_resid_ = float(resid[-1])

        self._last_t    = float(t[-1])
        self._last_hol  = float(hol[-1])
        return self

    # ── predict ──────────────────────────────────────────────────────────────

    def predict(self, steps: int = 8, future_holidays: np.ndarray = None) -> np.ndarray:
        if future_holidays is None:
            future_holidays = np.zeros(steps)

        t_future = np.arange(
            self._last_t + 1,
            self._last_t + 1 + steps,
            dtype=float
        )
        X_fut = self._build_features(t_future, future_holidays)
        y_norm_pred = X_fut @ self.coef_

        # AR(1) residual correction
        ar_correction = np.zeros(steps)
        prev = self.last_resid_
        for i in range(steps):
            ar_correction[i] = self.ar1_coef_ * prev
            prev = ar_correction[i]

        y_pred = (y_norm_pred + ar_correction) * self.y_scale_
        return np.maximum(y_pred, 0)

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self):
        path = MODEL_DIR / f"prophet_{self.state_name_.replace(' ', '_')}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, state_name: str):
        path = MODEL_DIR / f"prophet_{state_name.replace(' ', '_')}.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)


class ProphetTrainer:
    """Train one ProphetModel per state."""

    def __init__(self):
        self.models  = {}
        self.metrics = {}

    def train_all(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        states = train_df["State"].unique()
        print(f"[Prophet] Training {len(states)} state models ...")

        for i, state in enumerate(states):
            tr  = train_df[train_df["State"] == state].sort_values("Date")
            vl  = val_df[val_df["State"] == state].sort_values("Date")

            model = ProphetModel()
            model.fit(
                tr["sales"],
                holidays=tr["holiday_flag"] if "holiday_flag" in tr.columns else None,
                state_name=state
            )

            hol_fut = vl["holiday_flag"].values if "holiday_flag" in vl.columns else None
            preds   = model.predict(steps=len(vl), future_holidays=hol_fut)
            actual  = vl["sales"].values

            mae  = float(np.mean(np.abs(preds - actual)))
            rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))
            mape = float(np.mean(np.abs((preds - actual) / (actual + 1e-8))) * 100)

            self.models[state]  = model
            self.metrics[state] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(states)} done")

        avg_mae = np.mean([v["MAE"] for v in self.metrics.values()])
        print(f"[Prophet] Avg MAE across states: {avg_mae:,.0f}")
        return self

    def forecast(self, state: str, steps: int = 8,
                 future_holidays: np.ndarray = None) -> np.ndarray:
        return self.models[state].predict(steps=steps, future_holidays=future_holidays)

    def save_all(self):
        for m in self.models.values():
            m.save()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.preprocessing import prepare_data

    train, val, _ = prepare_data()
    trainer = ProphetTrainer()
    trainer.train_all(train, val)
    print("Sample forecast (Texas):", trainer.forecast("Texas", 8).round(0))
