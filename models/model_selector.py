"""
model_selector.py
─────────────────
Trains all four models, compares validation metrics per state,
automatically selects the best model, and generates the 8-week forecasts.

Selection criterion: lowest MAPE on the held-out validation set.
Tie-break: lowest RMSE.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from datetime import timedelta

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.preprocessing import prepare_data
from models.arima_model   import SARIMATrainer
from models.prophet_model import ProphetTrainer
from models.xgboost_model import XGBoostTrainer
from models.lstm_model    import LSTMTrainer

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


MODEL_NAMES = ["ARIMA", "Prophet", "XGBoost", "LSTM"]


class ModelSelector:
    """
    Orchestrates training, comparison, and selection of the best model
    per state. Produces final 8-week forecasts.
    """

    def __init__(self):
        self.trainers    = {}
        self.best_models = {}       # state → model name
        self.all_metrics = {}       # state → {model → metrics}
        self.forecasts   = {}       # state → {"dates": [...], "values": [...], "model": "..."}

    # ── training ─────────────────────────────────────────────────────────────

    def train(self):
        print("=" * 60)
        print("  FORECASTING SYSTEM — Training Pipeline")
        print("=" * 60)

        train_df, val_df, full_df = prepare_data(val_weeks=8)
        self._full_df = full_df
        self._val_df  = val_df
        self._last_date = full_df["Date"].max()

        # ── train each model family ──────────────────────────────────────────
        arima   = SARIMATrainer();  arima.train_all(train_df, val_df)
        prophet = ProphetTrainer(); prophet.train_all(train_df, val_df)
        xgb     = XGBoostTrainer(); xgb.train_all(train_df, val_df)
        lstm    = LSTMTrainer();    lstm.train_all(train_df, val_df)

        self.trainers = {
            "ARIMA":   arima,
            "Prophet": prophet,
            "XGBoost": xgb,
            "LSTM":    lstm,
        }

        # ── collect metrics and pick best model per state ────────────────────
        for state in full_df["State"].unique():
            state_metrics = {}
            for name, trainer in self.trainers.items():
                if state in trainer.metrics:
                    state_metrics[name] = trainer.metrics[state]

            self.all_metrics[state] = state_metrics

            # Select best by MAPE (lower is better), tie-break by RMSE
            best = min(
                state_metrics.items(),
                key=lambda x: (round(x[1]["MAPE"], 2), x[1]["RMSE"])
            )[0]
            self.best_models[state] = best

        self._generate_forecasts()
        self._save_results()
        self._print_summary()
        return self

    # ── forecast generation ───────────────────────────────────────────────────

    def _generate_forecasts(self):
        """Generate 8-week future forecasts using the best model per state."""
        last_date = self._last_date
        future_dates = [
            (last_date + timedelta(weeks=i + 1)).strftime("%Y-%m-%d")
            for i in range(8)
        ]

        for state in self._full_df["State"].unique():
            best = self.best_models[state]
            trainer = self.trainers[best]
            preds = trainer.forecast(state, steps=8)

            self.forecasts[state] = {
                "model":  best,
                "dates":  future_dates,
                "values": [round(float(v), 2) for v in preds],
            }

    # ── persistence ──────────────────────────────────────────────────────────

    def _save_results(self):
        # Save model selector state
        with open(OUTPUT_DIR / "model_selector.pkl", "wb") as f:
            pickle.dump(self, f)

        # Save forecasts as JSON
        with open(OUTPUT_DIR / "forecasts.json", "w") as f:
            json.dump(self.forecasts, f, indent=2)

        # Save metrics as JSON
        with open(OUTPUT_DIR / "metrics.json", "w") as f:
            json.dump(self.all_metrics, f, indent=2)

        # Save model selection summary as CSV
        rows = []
        for state, best in self.best_models.items():
            m = self.all_metrics[state][best]
            rows.append({
                "State":       state,
                "Best_Model":  best,
                "Val_MAE":     round(m["MAE"], 2),
                "Val_RMSE":    round(m["RMSE"], 2),
                "Val_MAPE_%":  round(m["MAPE"], 4),
            })
        summary_df = pd.DataFrame(rows).sort_values("State")
        summary_df.to_csv(OUTPUT_DIR / "model_selection_summary.csv", index=False)

        # Save full forecast table as CSV
        forecast_rows = []
        for state, fc in self.forecasts.items():
            for date, val in zip(fc["dates"], fc["values"]):
                forecast_rows.append({
                    "State": state,
                    "Forecast_Date": date,
                    "Forecasted_Sales": val,
                    "Best_Model": fc["model"],
                })
        fc_df = pd.DataFrame(forecast_rows).sort_values(["State", "Forecast_Date"])
        fc_df.to_csv(OUTPUT_DIR / "final_forecasts.csv", index=False)

        print(f"\n✓ Results saved to: {OUTPUT_DIR}")

    # ── summary ───────────────────────────────────────────────────────────────

    def _print_summary(self):
        print("\n" + "=" * 60)
        print("  MODEL SELECTION SUMMARY")
        print("=" * 60)

        from collections import Counter
        counts = Counter(self.best_models.values())
        for model, n in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {model:<12} → best for {n} states")

        print("\n  Sample forecasts (California, 8 weeks):")
        fc = self.forecasts.get("California", {})
        if fc:
            print(f"  Model used: {fc['model']}")
            for d, v in zip(fc["dates"], fc["values"]):
                print(f"    {d} : ${v:>18,.0f}")

    # ── API helpers ───────────────────────────────────────────────────────────

    def get_forecast(self, state: str, steps: int = 8) -> dict:
        if state not in self.forecasts:
            raise KeyError(f"State '{state}' not found.")
        fc = self.forecasts[state]
        return {
            "state":   state,
            "model":   fc["model"],
            "dates":   fc["dates"][:steps],
            "values":  fc["values"][:steps],
            "metrics": self.all_metrics.get(state, {}).get(fc["model"], {}),
        }

    def get_all_metrics(self, state: str) -> dict:
        return self.all_metrics.get(state, {})

    @classmethod
    def load(cls):
        for fname in ("model_selector.pkl", "selector_state.pkl"):
            path = OUTPUT_DIR / fname
            if path.exists():
                with open(path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, cls):
                    return data
                obj = cls.__new__(cls)
                obj.all_metrics  = data["all_metrics"]
                obj.best_models  = data["best_models"]
                obj.forecasts    = data["forecasts"]
                obj.trainers     = {}
                return obj
        raise FileNotFoundError("Model not trained yet. Run train.py first.")


if __name__ == "__main__":
    selector = ModelSelector()
    selector.train()
