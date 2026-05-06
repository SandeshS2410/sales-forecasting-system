"""
preprocessing.py
────────────────
Loads and cleans the raw sales Excel file, resamples every state-series
to a consistent weekly cadence, and engineers all required features.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sales_data.xlsx"


# ─── holidays (US federal, simplified) ────────────────────────────────────────
US_HOLIDAYS = pd.to_datetime([
    "2019-01-01","2019-07-04","2019-11-28","2019-12-25",
    "2020-01-01","2020-07-04","2020-11-26","2020-12-25",
    "2021-01-01","2021-07-04","2021-11-25","2021-12-25",
    "2022-01-01","2022-07-04","2022-11-24","2022-12-25",
    "2023-01-01","2023-07-04","2023-11-23","2023-12-25",
])


def load_raw() -> pd.DataFrame:
    """Read the Excel file and parse the Date column."""
    df = pd.read_excel(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.rename(columns={"Total": "sales"})
    return df[["State", "Date", "sales"]]


def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group by (State, week-ending Sunday) to get a consistent weekly series.
    Missing weeks are filled with linear interpolation, then forward/back-fill
    for any remaining NaNs at the edges.
    """
    df = df.copy()
    df["week"] = df["Date"].dt.to_period("W").apply(lambda p: p.end_time.normalize())

    weekly = (
        df.groupby(["State", "week"])["sales"]
        .sum()
        .reset_index()
        .rename(columns={"week": "Date"})
    )

    # Reindex each state to fill missing weeks
    all_weeks = pd.date_range(
        start=weekly["Date"].min(),
        end=weekly["Date"].max(),
        freq="W"
    )
    records = []
    for state, grp in weekly.groupby("State"):
        grp = grp.set_index("Date").reindex(all_weeks).rename_axis("Date")
        grp["sales"] = grp["sales"].interpolate(method="linear").ffill().bfill()
        grp["State"] = state
        records.append(grp.reset_index())

    out = pd.concat(records, ignore_index=True)
    out = out.sort_values(["State", "Date"]).reset_index(drop=True)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer all mandatory + auxiliary features.
    Lag features are added PER STATE (no leakage across states).
    """
    frames = []
    for state, grp in df.groupby("State"):
        g = grp.sort_values("Date").copy()

        # ── calendar features ────────────────────────────────────────────────
        g["day_of_week"]   = g["Date"].dt.dayofweek          # 0=Mon … 6=Sun
        g["week_of_year"]  = g["Date"].dt.isocalendar().week.astype(int)
        g["month"]         = g["Date"].dt.month
        g["quarter"]       = g["Date"].dt.quarter
        g["year"]          = g["Date"].dt.year
        g["is_month_end"]  = g["Date"].dt.is_month_end.astype(int)
        g["is_quarter_end"]= g["Date"].dt.is_quarter_end.astype(int)

        # ── holiday flag ─────────────────────────────────────────────────────
        # 1 if the week contains a major US holiday
        g["holiday_flag"] = g["Date"].apply(
            lambda d: int(any(abs((d - h).days) <= 3 for h in US_HOLIDAYS))
        )

        # ── lag features (t-1, t-7, t-30 in weeks → 1, 7, ~4) ───────────────
        # Dataset is weekly so "t-7 days" = lag-1, "t-30 days" ≈ lag-4
        g["lag_1"]  = g["sales"].shift(1)
        g["lag_4"]  = g["sales"].shift(4)   # ~monthly
        g["lag_52"] = g["sales"].shift(52)  # ~yearly seasonality

        # ── rolling statistics ───────────────────────────────────────────────
        g["roll_mean_4"]  = g["sales"].shift(1).rolling(4,  min_periods=1).mean()
        g["roll_std_4"]   = g["sales"].shift(1).rolling(4,  min_periods=1).std().fillna(0)
        g["roll_mean_12"] = g["sales"].shift(1).rolling(12, min_periods=1).mean()
        g["roll_std_12"]  = g["sales"].shift(1).rolling(12, min_periods=1).std().fillna(0)
        g["roll_mean_26"] = g["sales"].shift(1).rolling(26, min_periods=1).mean()

        # ── trend proxy ──────────────────────────────────────────────────────
        g["t"] = np.arange(len(g))

        frames.append(g)

    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(["State", "Date"]).reset_index(drop=True)
    return result


def train_val_split(df: pd.DataFrame, val_weeks: int = 8):
    """
    Time-based split: last `val_weeks` per state go to validation.
    No shuffling — strict temporal ordering to avoid leakage.
    """
    train_frames, val_frames = [], []
    for state, grp in df.groupby("State"):
        grp = grp.sort_values("Date")
        train_frames.append(grp.iloc[:-val_weeks])
        val_frames.append(grp.iloc[-val_weeks:])
    return pd.concat(train_frames), pd.concat(val_frames)


def prepare_data(val_weeks: int = 8):
    """Full pipeline: load → aggregate → engineer → split."""
    raw     = load_raw()
    weekly  = aggregate_weekly(raw)
    feat    = add_features(weekly)
    train, val = train_val_split(feat, val_weeks=val_weeks)
    return train, val, feat


if __name__ == "__main__":
    train, val, full = prepare_data()
    print(f"Train: {train.shape}  |  Val: {val.shape}")
    print(f"States: {full['State'].nunique()}")
    print(f"Date range: {full['Date'].min().date()} → {full['Date'].max().date()}")
    print(full.columns.tolist())
