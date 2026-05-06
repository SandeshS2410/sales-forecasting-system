"""
xgboost_model.py
────────────────
Gradient-boosted decision tree regressor implemented in pure numpy.
Uses the lag + rolling features built by preprocessing.py — exactly
the same approach as XGBoost with lag features.

In production with `pip install xgboost`, replace the GBTRegressor
class body with:
    from xgboost import XGBRegressor
    self.model = XGBRegressor(n_estimators=200, learning_rate=0.05,
                               max_depth=6, subsample=0.8, ...)
The fit/predict interface is identical, so model_selector.py needs no changes.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from copy import deepcopy

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs"
MODEL_DIR.mkdir(exist_ok=True)


# ─── lightweight decision stump ───────────────────────────────────────────────

class DecisionStump:
    """Single-feature single-split regression stump."""

    def __init__(self):
        self.feature_idx = None
        self.threshold   = None
        self.left_val    = 0.0
        self.right_val   = 0.0

    def fit(self, X: np.ndarray, r: np.ndarray):
        n, m = X.shape
        best_loss = np.inf
        for j in range(m):
            vals = np.unique(X[:, j])
            thresholds = (vals[:-1] + vals[1:]) / 2 if len(vals) > 1 else vals
            for thr in thresholds[:50]:   # cap for speed
                left  = r[X[:, j] <= thr]
                right = r[X[:, j] >  thr]
                if len(left) == 0 or len(right) == 0:
                    continue
                loss = np.sum((left  - left.mean())  ** 2) + \
                       np.sum((right - right.mean()) ** 2)
                if loss < best_loss:
                    best_loss        = loss
                    self.feature_idx = j
                    self.threshold   = thr
                    self.left_val    = left.mean()
                    self.right_val   = right.mean()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.feature_idx is None:
            return np.zeros(len(X))
        mask = X[:, self.feature_idx] <= self.threshold
        out  = np.where(mask, self.left_val, self.right_val)
        return out


# ─── gradient boosting ────────────────────────────────────────────────────────

class GBTRegressor:
    """
    Gradient Boosted Trees (MSE loss) with shrinkage.
    n_estimators: number of boosting rounds
    learning_rate: shrinkage factor (eta)
    """

    def __init__(self, n_estimators: int = 80, learning_rate: float = 0.08):
        self.n_estimators  = n_estimators
        self.learning_rate = learning_rate
        self.trees_        = []
        self.init_pred_    = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.init_pred_ = float(np.mean(y))
        F = np.full(len(y), self.init_pred_)
        for _ in range(self.n_estimators):
            r    = y - F           # negative gradient (MSE → residuals)
            tree = DecisionStump()
            tree.fit(X, r)
            update = tree.predict(X)
            F += self.learning_rate * update
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.init_pred_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        return F


# ─── feature columns used by the model ───────────────────────────────────────

FEATURE_COLS = [
    "lag_1", "lag_4", "lag_52",
    "roll_mean_4", "roll_std_4",
    "roll_mean_12", "roll_std_12",
    "roll_mean_26",
    "day_of_week", "week_of_year", "month", "quarter",
    "is_month_end", "is_quarter_end",
    "holiday_flag", "t",
]


class XGBoostModel:
    """Per-state XGBoost wrapper."""

    def __init__(self):
        self.model       = GBTRegressor(n_estimators=150, learning_rate=0.08)
        self.state_name_ = ""
        self.feature_cols_ = None

    def _extract_X(self, df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in FEATURE_COLS if c in df.columns]
        self.feature_cols_ = cols
        X = df[cols].values.astype(float)
        X = np.nan_to_num(X, nan=0.0)
        return X

    def fit(self, df: pd.DataFrame, state_name: str = ""):
        self.state_name_ = state_name
        df = df.sort_values("Date").copy()
        # Drop first few rows where lags are NaN
        df = df.dropna(subset=["lag_1", "lag_4"])
        X = self._extract_X(df)
        y = df["sales"].values.astype(float)
        self.model.fit(X, y)
        # Save the last row for recursive forecasting
        self._last_row = df.iloc[[-1]].copy()
        self._full_df  = df.copy()
        return self

    def predict(self, steps: int = 8) -> np.ndarray:
        """
        Recursive multi-step forecast.
        Each step updates lag features before predicting the next point.
        """
        history = self._full_df.copy()
        preds   = []

        for step in range(steps):
            last = history.iloc[-1]
            # Build next-step row
            next_date = last["Date"] + pd.Timedelta(weeks=1)
            next_row  = pd.Series({
                "Date":          next_date,
                "sales":         np.nan,
                "State":         self.state_name_,
                "lag_1":         last["sales"],
                "lag_4":         history.iloc[-4]["sales"] if len(history) >= 4 else last["sales"],
                "lag_52":        history.iloc[-52]["sales"] if len(history) >= 52 else last["sales"],
                "roll_mean_4":   history["sales"].iloc[-4:].mean(),
                "roll_std_4":    history["sales"].iloc[-4:].std(ddof=0) if len(history) >= 4 else 0,
                "roll_mean_12":  history["sales"].iloc[-12:].mean(),
                "roll_std_12":   history["sales"].iloc[-12:].std(ddof=0) if len(history) >= 12 else 0,
                "roll_mean_26":  history["sales"].iloc[-26:].mean(),
                "day_of_week":   next_date.dayofweek,
                "week_of_year":  next_date.isocalendar()[1],
                "month":         next_date.month,
                "quarter":       (next_date.month - 1) // 3 + 1,
                "is_month_end":  int(next_date.is_month_end),
                "is_quarter_end":int(next_date.is_quarter_end),
                "holiday_flag":  0,
                "t":             last["t"] + 1,
            })

            X_next = np.nan_to_num(
                next_row[self.feature_cols_].values.astype(float).reshape(1, -1),
                nan=0.0
            )
            y_hat = float(self.model.predict(X_next)[0])
            y_hat = max(y_hat, 0)
            preds.append(y_hat)

            next_row["sales"] = y_hat
            history = pd.concat([history, next_row.to_frame().T], ignore_index=True)

        return np.array(preds)

    def save(self):
        path = MODEL_DIR / f"xgboost_{self.state_name_.replace(' ', '_')}.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, state_name: str):
        path = MODEL_DIR / f"xgboost_{state_name.replace(' ', '_')}.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)


class XGBoostTrainer:
    """Train one XGBoostModel per state."""

    def __init__(self):
        self.models  = {}
        self.metrics = {}

    def train_all(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        states = train_df["State"].unique()
        print(f"[XGBoost] Training {len(states)} state models ...")

        for i, state in enumerate(states):
            tr  = train_df[train_df["State"] == state].sort_values("Date")
            vl  = val_df[val_df["State"] == state].sort_values("Date")

            model = XGBoostModel()
            model.fit(tr, state_name=state)

            preds  = model.predict(steps=len(vl))
            actual = vl["sales"].values

            mae  = float(np.mean(np.abs(preds - actual)))
            rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))
            mape = float(np.mean(np.abs((preds - actual) / (actual + 1e-8))) * 100)

            self.models[state]  = model
            self.metrics[state] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(states)} done")

        avg_mae = np.mean([v["MAE"] for v in self.metrics.values()])
        print(f"[XGBoost] Avg MAE across states: {avg_mae:,.0f}")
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
    trainer = XGBoostTrainer()
    trainer.train_all(train, val)
    print("Sample forecast (Florida):", trainer.forecast("Florida", 8).round(0))
