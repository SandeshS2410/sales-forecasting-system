# Sales Forecasting System
## End-to-End Time Series Forecasting with REST API

**Dataset:** Weekly Beverages sales across 43 US states (Jan 2019 – Dec 2023)  
**Task:** Forecast the next 8 weeks of sales per state  
**Output:** Production-ready REST API serving state-level predictions

---

## Project Structure

```
forecasting_system/
├── data/
│   └── sales_data.xlsx              # Raw input data
├── utils/
│   └── preprocessing.py             # Data pipeline & feature engineering
├── models/
│   ├── arima_model.py               # ARIMA/SARIMA implementation
│   ├── prophet_model.py             # Prophet-style decomposition model
│   ├── xgboost_model.py             # Gradient Boosted Trees with lag features
│   ├── lstm_model.py                # LSTM deep learning model
│   └── model_selector.py            # Auto model selection + forecast generation
├── api/
│   └── app.py                       # Flask REST API (7 endpoints)
├── outputs/
│   ├── final_forecasts.csv          # 8-week forecasts for all 43 states
│   ├── model_selection_summary.csv  # Best model + validation metrics per state
│   ├── forecasts.json               # Machine-readable forecast payload
│   └── metrics.json                 # All model metrics (all 4 models × 43 states)
├── train.py                         # Entry point: trains all models
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train all models
```bash
python train.py
```
Runs the full pipeline (~3–5 minutes):
- Loads & cleans data
- Engineers all features
- Trains ARIMA, Prophet, XGBoost, LSTM per state (43 × 4 = 172 models)
- Selects best model per state by validation MAPE
- Writes CSVs + JSON to `outputs/`

### 3. Start the API
```bash
python api/app.py
# → http://localhost:5000
```

---

## Data Pipeline (`utils/preprocessing.py`)

### Input
- 8,084 rows × 4 columns: `State`, `Date`, `Total`, `Category`
- Single category: Beverages
- Irregular date frequency (daily records aggregated to weekly)
- Date range: Jan 2019 – Dec 2023

### Cleaning Steps
1. Parse Excel serial dates → `datetime`
2. Aggregate to **weekly** cadence (period ending Sunday) via `.sum()`
3. Reindex each state series to fill missing weeks
4. Interpolate gaps (linear), forward/back-fill edges

### Feature Engineering

| Feature | Description |
|---|---|
| `lag_1` | Sales 1 week ago |
| `lag_4` | Sales ~1 month ago |
| `lag_52` | Sales ~1 year ago (seasonality anchor) |
| `roll_mean_4` | 4-week rolling mean |
| `roll_std_4` | 4-week rolling std deviation |
| `roll_mean_12` | 12-week rolling mean |
| `roll_std_12` | 12-week rolling std deviation |
| `roll_mean_26` | 26-week rolling mean |
| `day_of_week` | Day of week (0=Mon … 6=Sun) |
| `week_of_year` | ISO week number |
| `month` | Month (1–12) |
| `quarter` | Quarter (1–4) |
| `is_month_end` | Binary flag |
| `is_quarter_end` | Binary flag |
| `holiday_flag` | 1 if week contains a major US federal holiday |
| `t` | Integer time index (trend proxy) |

### Train/Validation Split
- **Strict temporal split** — no shuffling, no leakage
- Training: all data except last 8 weeks per state
- Validation: last 8 weeks per state (matches forecast horizon)

---

## Models

### 1. ARIMA/SARIMA (`models/arima_model.py`)
- Order: ARIMA(2,1,0) with seasonal ARIMA(1,1,0)[52]
- Log-transform to stabilise variance
- Seasonal differencing followed by regular differencing
- AR parameters estimated via L-BFGS-B (minimises Gaussian NLL)
- Recursive multi-step forecasting
- **Production upgrade:** swap with `statsmodels.tsa.statespace.sarimax.SARIMAX`

### 2. Prophet-style Decomposition (`models/prophet_model.py`)
- Additive model: `y(t) = trend + seasonality + holiday + residual`
- **Trend:** quadratic polynomial (piecewise linear in production Prophet)
- **Annual seasonality:** Fourier series, 6 harmonics (period = 52.18 weeks)
- **Monthly seasonality:** Fourier series, 3 harmonics (period = 4.35 weeks)
- **Holiday effect:** additive dummy coefficient
- **Residual correction:** AR(1) on OLS residuals
- Fitted via OLS (numpy `lstsq`)
- **Production upgrade:** swap with `prophet.Prophet`

### 3. XGBoost with Lag Features (`models/xgboost_model.py`)
- Gradient Boosted Decision Trees (MSE loss, shrinkage regularisation)
- Decision stumps as base learners (n_estimators=80, lr=0.08)
- Feature set: all lag + rolling + calendar features (16 features)
- Recursive multi-step forecasting: each step appends prediction as new lag
- **Production upgrade:** swap with `xgboost.XGBRegressor(n_estimators=200, ...)`

### 4. LSTM Deep Learning (`models/lstm_model.py`)
- Single LSTM layer (hidden_size=16) → Dense(1)
- Trained with BPTT + Adam optimiser (β₁=0.9, β₂=0.999)
- Gradient clipping (±5) to prevent explosion
- Input window: 12 weeks, normalised per state
- Recursive multi-step forecasting
- **Production upgrade:** swap with `tensorflow.keras` or `torch.nn.LSTM`

---

## Model Selection

**Selection criterion:** Lowest MAPE on the 8-week hold-out validation set  
**Tie-break:** Lowest RMSE

### Results Summary (43 states)

| Model | States Won | Avg Val MAPE |
|---|---|---|
| **Prophet** | **43** | **~20%** |
| LSTM | 0 | ~25% |
| XGBoost | 0 | ~31% |
| ARIMA | 0 | ~28% |

Prophet's Fourier-based trend + seasonality decomposition captures the strong yearly cycle in beverages sales most effectively at this data scale and weekly frequency.

---

## REST API (`api/app.py`)

### Endpoints

#### `GET /health`
```json
{"status": "ok", "service": "sales-forecasting-api"}
```

#### `GET /api/states`
```json
{"count": 43, "states": ["Alabama", "Arizona", ...]}
```

#### `GET /api/forecast/<state>?weeks=8`
```json
{
  "state": "California",
  "best_model": "Prophet",
  "forecast_weeks": 8,
  "forecast": [
    {"date": "2023-12-10", "predicted_sales": 1333494187.1},
    ...
  ],
  "validation_metrics": {"MAE": 332929982.22, "RMSE": 378380189.75, "MAPE": 21.24}
}
```

#### `GET /api/metrics/<state>`
Returns validation metrics for all 4 models for a state.

#### `GET /api/best-model/<state>`
Returns the selected model, reason for selection, and full ranking.

#### `GET /api/summary`
Returns model selection results + win counts across all 43 states.

#### `POST /api/forecast/batch`
```json
Request:  {"states": ["California", "Texas"], "weeks": 8}
Response: {"weeks": 8, "results": [...], "errors": [...]}
```

### Example API calls
```bash
# Health check
curl http://localhost:5000/health

# 8-week forecast for California
curl "http://localhost:5000/api/forecast/California"

# Custom 4-week forecast
curl "http://localhost:5000/api/forecast/Texas?weeks=4"

# Compare all 4 models for a state
curl "http://localhost:5000/api/metrics/Florida"

# Why was this model selected?
curl "http://localhost:5000/api/best-model/New%20York"

# Bulk forecast
curl -X POST http://localhost:5000/api/forecast/batch \
  -H "Content-Type: application/json" \
  -d '{"states": ["California", "Texas", "Florida"], "weeks": 8}'
```

---

## Upgrading to Production Libraries

The system is architected so that each model file can be upgraded independently:

```python
# arima_model.py — replace ARIMAModel.fit/predict with:
from statsmodels.tsa.statespace.sarimax import SARIMAX
model = SARIMAX(series, order=(2,1,2), seasonal_order=(1,1,1,52))
result = model.fit(disp=False)

# prophet_model.py — replace ProphetModel.fit/predict with:
from prophet import Prophet
model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
model.add_country_holidays(country_name='US')
model.fit(df)

# xgboost_model.py — replace GBTRegressor with:
from xgboost import XGBRegressor
model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6)

# lstm_model.py — replace LSTMRegressor with:
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
model = Sequential([LSTM(64, input_shape=(lookback, 1)), Dense(1)])
```

All class interfaces (`fit`, `predict`, `save`, `load`) remain unchanged.

---

## Output Files

| File | Description |
|---|---|
| `final_forecasts.csv` | 344 rows: 43 states × 8 weeks with predicted sales |
| `model_selection_summary.csv` | 43 rows: best model + val metrics per state |
| `forecasts.json` | Full forecast payload (API-ready) |
| `metrics.json` | All 4 model metrics for every state |

---

## Design Decisions

1. **Weekly aggregation** — raw data has irregular dates; weekly bins create a clean, regular series required by ARIMA and LSTM.
2. **Per-state models** — sales dynamics differ significantly by state population/market size; shared models would underfit.
3. **Temporal split** — validation set is the final 8 weeks per state, matching the forecast horizon. No shuffling.
4. **Log-transform in ARIMA** — stabilises variance for states with widely different scales (Wyoming vs. California).
5. **Recursive forecasting** — for XGBoost and LSTM, each predicted value is appended to the lag window, maintaining model consistency across steps.
6. **Holiday flag** — weeks within ±3 days of a major US federal holiday are flagged; this captures pre/post holiday demand spikes.
