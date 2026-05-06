"""
app.py
──────
Production-style Flask REST API for the forecasting system.

Endpoints
─────────
GET  /health                              → health check
GET  /api/states                          → list all states
GET  /api/forecast/<state>               → 8-week forecast for a state
GET  /api/forecast/<state>?weeks=N       → N-week forecast (1–52)
GET  /api/metrics/<state>                → all model metrics for a state
GET  /api/best-model/<state>             → which model was selected & why
GET  /api/summary                        → model selection summary (all states)
POST /api/forecast/batch                 → bulk forecast for multiple states
     body: {"states": ["California", "Texas"], "weeks": 8}
"""

import sys
import json
import traceback
from pathlib import Path

from flask import Flask, jsonify, request, abort

# Make project root importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.model_selector import ModelSelector, OUTPUT_DIR

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# ── load trained model (lazy, cached) ─────────────────────────────────────────

_selector = None

def get_selector() -> ModelSelector:
    global _selector
    if _selector is None:
        _selector = ModelSelector.load()
    return _selector


# ── error helpers ─────────────────────────────────────────────────────────────

def _error(msg: str, status: int = 400):
    return jsonify({"error": msg}), status

def _validate_weeks(w):
    try:
        w = int(w)
        assert 1 <= w <= 52
        return w
    except Exception:
        return None


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    """Simple health check."""
    return jsonify({"status": "ok", "service": "sales-forecasting-api"})


@app.route("/api/states")
def list_states():
    """Return sorted list of all available states."""
    sel = get_selector()
    states = sorted(sel.forecasts.keys())
    return jsonify({"count": len(states), "states": states})


@app.route("/api/forecast/<state>")
def forecast(state: str):
    """
    8-week (default) sales forecast for a single state.
    Optional query param: ?weeks=N (1–52)
    """
    sel   = get_selector()
    weeks = _validate_weeks(request.args.get("weeks", 8))
    if weeks is None:
        return _error("'weeks' must be an integer between 1 and 52.")

    # Case-insensitive state lookup
    state_map = {s.lower(): s for s in sel.forecasts.keys()}
    canonical = state_map.get(state.lower())
    if canonical is None:
        return _error(f"State '{state}' not found. Use /api/states to list valid states.", 404)

    try:
        result = sel.get_forecast(canonical, steps=weeks)
        return jsonify({
            "state":            result["state"],
            "best_model":       result["model"],
            "forecast_weeks":   weeks,
            "forecast": [
                {"date": d, "predicted_sales": v}
                for d, v in zip(result["dates"][:weeks], result["values"][:weeks])
            ],
            "validation_metrics": result["metrics"],
        })
    except Exception as e:
        return _error(str(e), 500)


@app.route("/api/metrics/<state>")
def metrics(state: str):
    """Return validation metrics for all four models for a given state."""
    sel      = get_selector()
    state_map = {s.lower(): s for s in sel.all_metrics.keys()}
    canonical = state_map.get(state.lower())
    if canonical is None:
        return _error(f"State '{state}' not found.", 404)

    all_m = sel.get_all_metrics(canonical)
    best  = sel.best_models[canonical]

    return jsonify({
        "state":       canonical,
        "best_model":  best,
        "models": {
            name: {
                "MAE":    round(m["MAE"], 2),
                "RMSE":   round(m["RMSE"], 2),
                "MAPE_%": round(m["MAPE"], 4),
                "selected": name == best,
            }
            for name, m in all_m.items()
        }
    })


@app.route("/api/best-model/<state>")
def best_model(state: str):
    """Explain which model was selected for a state and why."""
    sel      = get_selector()
    state_map = {s.lower(): s for s in sel.best_models.keys()}
    canonical = state_map.get(state.lower())
    if canonical is None:
        return _error(f"State '{state}' not found.", 404)

    best   = sel.best_models[canonical]
    all_m  = sel.all_metrics[canonical]
    ranked = sorted(all_m.items(), key=lambda x: (round(x[1]["MAPE"], 2), x[1]["RMSE"]))

    return jsonify({
        "state":       canonical,
        "best_model":  best,
        "reason":      "Lowest MAPE on 8-week hold-out validation set (tie-break: RMSE)",
        "ranking": [
            {"rank": i + 1, "model": name, "MAPE_%": round(m["MAPE"], 4), "RMSE": round(m["RMSE"], 2)}
            for i, (name, m) in enumerate(ranked)
        ]
    })


@app.route("/api/summary")
def summary():
    """Aggregated model-selection results across all states."""
    sel = get_selector()
    from collections import Counter

    counts  = Counter(sel.best_models.values())
    states  = sorted(sel.best_models.keys())

    rows = []
    for st in states:
        best = sel.best_models[st]
        m    = sel.all_metrics[st][best]
        rows.append({
            "state":      st,
            "best_model": best,
            "MAPE_%":     round(m["MAPE"], 4),
            "RMSE":       round(m["RMSE"], 2),
        })

    return jsonify({
        "total_states":    len(states),
        "model_wins":      dict(counts),
        "state_summaries": rows,
    })


@app.route("/api/forecast/batch", methods=["POST"])
def batch_forecast():
    """
    Bulk forecast for a list of states.
    Request body: {"states": ["California", "Texas"], "weeks": 8}
    """
    body = request.get_json(silent=True)
    if not body or "states" not in body:
        return _error("Request body must include 'states' list.")

    states = body["states"]
    weeks  = _validate_weeks(body.get("weeks", 8))
    if weeks is None:
        return _error("'weeks' must be an integer between 1 and 52.")
    if not isinstance(states, list) or len(states) == 0:
        return _error("'states' must be a non-empty list.")
    if len(states) > 50:
        return _error("Batch size limit is 50 states per request.")

    sel       = get_selector()
    state_map = {s.lower(): s for s in sel.forecasts.keys()}
    results, errors = [], []

    for state in states:
        canonical = state_map.get(state.lower())
        if canonical is None:
            errors.append({"state": state, "error": "Not found"})
            continue
        try:
            fc = sel.get_forecast(canonical, steps=weeks)
            results.append({
                "state":      canonical,
                "best_model": fc["model"],
                "forecast": [
                    {"date": d, "predicted_sales": v}
                    for d, v in zip(fc["dates"][:weeks], fc["values"][:weeks])
                ],
            })
        except Exception as e:
            errors.append({"state": state, "error": str(e)})

    return jsonify({
        "weeks":   weeks,
        "results": results,
        "errors":  errors,
    })


# ── run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting Sales Forecasting API ...")
    print("  Train model first: python train.py")
    app.run(host="0.0.0.0", port=5000, debug=False)
