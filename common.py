"""Shared loader, the fixed time windows and the model, used by every notebook.

Keeping these in one place means every module sees exactly the same hours, the same
windows and the same model: change them here and they change everywhere.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

RAW = Path(__file__).resolve().parent / "data" / "raw"

# The fixed timeline (see CURRICULUM.md, "The timeline every module replays").
TRAIN_START = "2011-01-01"   # first training hour
LAUNCH_MONTH = "2011-06"     # the launch check: graded before go-live, never trained on
LIVE_START = "2011-07"       # first live month; live months run to 2012-12

# The columns the model reads. Calendar columns that only move forward (year, month,
# season) are left out: the training hours hold only January to May 2011, so a model
# would meet month and year values it never saw.
FEATURES = ["hour", "weekday", "working_day", "holiday", "weather",
            "temp_c", "feels_like_c", "humidity", "wind_kmh"]

WEATHER = {1: "clear or partly cloudy", 2: "mist or cloudy", 3: "light rain or snow", 4: "heavy rain or snow"}


def load_hours() -> pd.DataFrame:
    """UCI Bike Sharing, hour.csv: one row per hour, 2011-01-01 to 2012-12-31 (17,379 hours).

    The file stores weather as fractions of a fixed maximum (its Readme): temperature ÷ 41,
    feels-like temperature ÷ 50, humidity ÷ 100, wind speed ÷ 67. They are turned back into
    degrees Celsius, percent and km/h here. `rentals` is the file's `cnt`: bikes rented in that hour.
    """
    d = pd.read_csv(RAW / "hour.csv", parse_dates=["dteday"])
    out = pd.DataFrame({
        "date":         d["dteday"],
        "month":        d["dteday"].dt.to_period("M"),
        "hour":         d["hr"],
        "weekday":      d["weekday"],          # 0 = Sunday ... 6 = Saturday
        "working_day":  d["workingday"],       # 1 = neither weekend nor holiday
        "holiday":      d["holiday"],
        "weather":      d["weathersit"],       # 1 to 4, see WEATHER
        "temp_c":       d["temp"] * 41,
        "feels_like_c": d["atemp"] * 50,
        "humidity":     d["hum"] * 100,
        "wind_kmh":     d["windspeed"] * 67,
        "rentals":      d["cnt"],
    })
    return out


def windows(d: pd.DataFrame):
    """Split the hours by the fixed timeline: (training, launch check, live) DataFrames."""
    train = d[d["month"] < pd.Period(LAUNCH_MONTH)]
    launch = d[d["month"] == pd.Period(LAUNCH_MONTH)]
    live = d[d["month"] >= pd.Period(LIVE_START)]
    return train, launch, live


def make_model() -> RandomForestRegressor:
    """The deployed model: a random forest of 300 trees, at least 5 hours per leaf (chosen, not tuned)."""
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0)
