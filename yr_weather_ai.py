# yr_weather_ai.py
from __future__ import annotations

import datetime as dt
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ===== CONFIG =====
# Location (your coordinates)
PLACE_NAME = "HomeLocation"
LAT = 60.256194
LON = 18.347758

# User-Agent required by MET / Yr API
YR_USER_AGENT = "FelixWeatherAI/0.1 https://github.com/felle64"

# ===== OPEN-METEO DATA FETCHING =====


def fetch_open_meteo_df(
    lat: float = LAT,
    lon: float = LON,
) -> pd.DataFrame:
    """Fetch hourly forecast from Open-Meteo and return as a DataFrame.

    Columns:
      - time (datetime, UTC)
      - temperature (°C)
      - humidity (%)
      - precip (mm)
      - snow (cm or mm depending on API docs; treated as relative amount)
      - pop (precipitation probability, %)
      - hour (0-23)
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,snowfall,precipitation_probability",
        "timezone": "UTC",
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Failed to fetch Open-Meteo data: {e}")

    data = resp.json()
    hourly = data.get("hourly", {})
    times = hourly.get("time")
    temps = hourly.get("temperature_2m")
    hums = hourly.get("relative_humidity_2m")
    precips = hourly.get("precipitation")
    snows = hourly.get("snowfall")
    pops = hourly.get("precipitation_probability")

    if not times or temps is None:
        raise RuntimeError("Open-Meteo response missing expected hourly data.")

    records: List[dict] = []
    for i, t_str in enumerate(times):
        try:
            # e.g. "2025-11-25T22:00"
            t = dt.datetime.fromisoformat(t_str)
        except Exception:
            continue

        temp = float(temps[i]) if i < len(temps) else np.nan
        hum = float(hums[i]) if hums is not None and i < len(hums) else np.nan
        precip = float(precips[i]) if precips is not None and i < len(precips) else np.nan
        snow = float(snows[i]) if snows is not None and i < len(snows) else np.nan
        pop = float(pops[i]) if pops is not None and i < len(pops) else np.nan

        rec = {
            "time": t,
            "temperature": temp,
            "humidity": hum,
            "precip": precip,
            "snow": snow,
            "pop": pop,
            "hour": t.hour,
        }
        records.append(rec)

    df = pd.DataFrame(records).sort_values("time").reset_index(drop=True)
    print(f"[INFO] Open-Meteo dataframe built with {len(df)} rows")
    return df


def fetch_yr_df(
    lat: float = LAT,
    lon: float = LON,
) -> pd.DataFrame:
    """Fetch forecast from MET / Yr Locationforecast 2.0 (compact) API.

    Returns a DataFrame with:
      - time
      - yr_temp
      - yr_precip
      - yr_prob_snow (if available, else NaN)
    """
    url = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
    params = {
        "lat": lat,
        "lon": lon,
    }
    headers = {
        "User-Agent": YR_USER_AGENT,
    }

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        print(f"[WARN] Failed to fetch Yr/MET data: {e}")
        return pd.DataFrame()

    data = resp.json()
    timeseries = data.get("properties", {}).get("timeseries", [])
    if not timeseries:
        print("[WARN] Yr/MET response has no timeseries.")
        return pd.DataFrame()

    records: List[dict] = []
    for ts in timeseries:
        t_str = ts.get("time")
        if not t_str:
            continue

        # Example: "2025-11-25T22:00:00Z"
        try:
            t = dt.datetime.fromisoformat(t_str.replace("Z", "+00:00")).replace(tzinfo=None)
        except Exception:
            continue

        data_obj = ts.get("data", {})
        instant_details = data_obj.get("instant", {}).get("details", {}) or {}
        temp = instant_details.get("air_temperature")

        next1_details = data_obj.get("next_1_hours", {}).get("details", {}) or {}
        precip = next1_details.get("precipitation_amount")

        next6_details = data_obj.get("next_6_hours", {}).get("details", {}) or {}
        prob_snow = next6_details.get("probability_of_snow")

        rec = {
            "time": t,
            "yr_temp": float(temp) if temp is not None else np.nan,
            "yr_precip": float(precip) if precip is not None else np.nan,
            "yr_prob_snow": float(prob_snow) if prob_snow is not None else np.nan,
        }
        records.append(rec)

    if not records:
        print("[WARN] No usable Yr/MET records.")
        return pd.DataFrame()

    df_yr = pd.DataFrame(records).sort_values("time").reset_index(drop=True)
    print(f"[INFO] Yr/MET dataframe built with {len(df_yr)} rows")
    return df_yr


def add_yr_features(
    df: pd.DataFrame,
    lat: float = LAT,
    lon: float = LON,
) -> pd.DataFrame:
    """Enrich the Open-Meteo dataframe with Yr/MET forecast features.

    Adds columns:
      - yr_temp
      - yr_precip
      - yr_prob_snow
    matched by nearest timestamp (within 1 hour).
    """
    df_yr = fetch_yr_df(lat=lat, lon=lon)
    if df_yr.empty:
        print("[WARN] Yr/MET dataframe empty; skipping Yr feature merge.")
        return df

    df = df.sort_values("time")
    df_yr = df_yr.sort_values("time")

    df_merged = pd.merge_asof(
        df,
        df_yr,
        on="time",
        direction="nearest",
        tolerance=pd.Timedelta("1h"),
    )

    print("[INFO] Added Yr/MET features: yr_temp, yr_precip, yr_prob_snow")
    return df_merged


# ===== SUPERVISED DATA & MODEL TRAINING =====


def make_supervised(
    df: pd.DataFrame,
    horizon_hours: int = 3,
) -> pd.DataFrame:
    """
    For each row, find the temp horizon_hours into the future and
    store as 'target_temp'.

    We find the next row where time >= current_time + horizon_hours.
    """
    df = df.copy()
    times = df["time"].values
    temps = df["temperature"].values

    target = np.full(len(df), np.nan)
    horizon = pd.Timedelta(hours=horizon_hours)

    j = 0
    for i in range(len(df)):
        t0 = times[i]
        # move j forward until we reach t0 + horizon
        while j < len(df) and (times[j] - t0) < horizon:
            j += 1
        if j < len(df):
            target[i] = temps[j]

    df["target_temp"] = target
    df = df.dropna(subset=["target_temp"]).reset_index(drop=True)
    print(f"[INFO] Supervised rows after horizon {horizon_hours}h: {len(df)}")
    return df


def train_model(
    df: pd.DataFrame,
    model_path: str = "yr_weather_model.pkl",
    horizon_hours: int = 3,
) -> RandomForestRegressor:
    """
    Train a RandomForestRegressor to predict target_temp from
    temperature, humidity, hour, and (optionally) precip/snow/pop,
    for a given prediction horizon in hours.
    """
    # Simple feature engineering: hour as sin/cos
    df = df.copy()
    hour_rad = 2 * np.pi * df["hour"] / 24.0
    df["hour_sin"] = np.sin(hour_rad)
    df["hour_cos"] = np.cos(hour_rad)

    feature_cols = ["temperature", "humidity", "hour_sin", "hour_cos"]
    # Optionally include Open-Meteo and Yr/MET features if present
    for extra in ["precip", "snow", "pop", "yr_temp", "yr_precip", "yr_prob_snow"]:
        if extra in df.columns:
            feature_cols.append(extra)

    X = df[feature_cols].ffill().bfill()
    y = df["target_temp"]

    # Time-series style split: last 20% as test
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"[INFO] MAE ({horizon_hours}h ahead) on hold-out: {mae:.2f} °C")

    joblib.dump(model, model_path)
    print(f"[INFO] Saved model to {model_path}")
    return model


def load_model(model_path: str = "yr_weather_model.pkl") -> RandomForestRegressor:
    return joblib.load(model_path)


# ===== PREDICTION & SNOW DETECTION USING OPEN-METEO DATA =====


def _find_row_for_time(df: pd.DataFrame, target_time: dt.datetime) -> Optional[int]:
    """Return index of the first row with time >= target_time, or None."""
    df_sorted = df.sort_values("time").reset_index(drop=True)
    
    # Ensure target_time is timezone-naive if the dataframe times are naive
    if target_time.tzinfo is not None:
        target_time = target_time.replace(tzinfo=None)
    
    # Use pandas comparison which handles datetime properly
    mask = df_sorted["time"] >= target_time
    matching_indices = df_sorted.index[mask]
    
    if len(matching_indices) > 0:
        return int(matching_indices[0])
    return None


def predict_for_horizon(
    model: RandomForestRegressor,
    df: pd.DataFrame,
    horizon_hours: int,
) -> None:
    """
    Use the trained model + current Open-Meteo row to predict
    temperature `horizon_hours` ahead, and compare with Open-Meteo's
    own forecast (and Yr/MET if available).
    """
    df = df.sort_values("time").reset_index(drop=True)

    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    idx_now = _find_row_for_time(df, now)
    if idx_now is None:
        print("[WARN] No forecast rows at or after 'now'; cannot predict.")
        return

    row_now = df.iloc[idx_now]
    temp_now = float(row_now["temperature"])
    hum_now = float(row_now.get("humidity", 50.0))
    hour = int(row_now["hour"])
    precip_now = float(row_now.get("precip", 0.0))
    snow_now = float(row_now.get("snow", 0.0))
    pop_now = float(row_now.get("pop", 0.0))

    hour_rad = 2 * np.pi * hour / 24.0
    hour_sin = np.sin(hour_rad)
    hour_cos = np.cos(hour_rad)

    # Build feature vector in the exact same order as in train_model
    feature_values = [temp_now, hum_now, hour_sin, hour_cos]
    feature_cols = ["temperature", "humidity", "hour_sin", "hour_cos"]
    
    # Include optional features in the same order as train_model
    # Only include features that exist in the dataframe (matching training logic)
    extras_names = ["precip", "snow", "pop", "yr_temp", "yr_precip", "yr_prob_snow"]
    for name in extras_names:
        if name in df.columns:
            val = row_now.get(name, 0.0)
            feature_values.append(float(val) if not pd.isna(val) else 0.0)
            feature_cols.append(name)

    # Create DataFrame with feature names to match training (avoids sklearn warning)
    X = pd.DataFrame([feature_values], columns=feature_cols)
    target_time = row_now["time"] + dt.timedelta(hours=horizon_hours)

    pred_temp = model.predict(X)[0]

    idx_future = _find_row_for_time(df, target_time)
    if idx_future is not None:
        temp_future = float(df.iloc[idx_future]["temperature"])
    else:
        temp_future = float("nan")

    # Also look up Yr/MET temperature at ~that time, if available
    if idx_future is not None and "yr_temp" in df.columns:
        yr_val = df.iloc[idx_future].get("yr_temp", np.nan)
        yr_temp_future = float(yr_val) if not pd.isna(yr_val) else float("nan")
    else:
        yr_temp_future = float("nan")

    print(f"\n=== {horizon_hours}h Ahead Temperature Prediction (Open-Meteo + Yr/MET) ===")
    print(f"Location: {PLACE_NAME} (lat={LAT}, lon={LON})")
    print(f"Now time (from forecast): {row_now['time']} UTC")
    print(f"Current temp: {temp_now:.1f} °C, RH: {hum_now:.0f} %")
    print(f"\nYour AI prediction for {target_time} UTC: {pred_temp:.1f} °C")
    print(f"Open-Meteo temp at ~that time:          {temp_future:.1f} °C")
    if not np.isnan(yr_temp_future):
        print(f"Yr/MET temp at ~that time:              {yr_temp_future:.1f} °C")
    print("===============================================")


def find_next_snow(
    df: pd.DataFrame,
    temp_threshold: float = 1.5,
    precip_threshold: float = 0.1,
) -> None:
    """Scan the forecast from 'now' forward and report the first time
    where it is likely to snow at the configured location.

    Heuristic for "snow":
      - temperature <= temp_threshold (°C), and
      - precip >= precip_threshold OR snow > 0,
        OR pop (precip probability) >= 50%.
    """
    df = df.sort_values("time").reset_index(drop=True)
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

    candidates = []
    for _, row in df.iterrows():
        t = row["time"]
        if t < now:
            continue

        temp = float(row["temperature"])
        precip = float(row.get("precip", 0.0))
        snow = float(row.get("snow", 0.0))
        pop = float(row.get("pop", 0.0))

        is_cold_enough = temp <= temp_threshold
        has_precip = precip >= precip_threshold or snow > 0.0
        high_prob_snow = pop >= 50.0

        if is_cold_enough and (has_precip or high_prob_snow):
            candidates.append((t, temp, precip, snow, pop))

    print("\n=== Snow detector (Open-Meteo) ===")
    print(f"Location: {PLACE_NAME} (lat={LAT}, lon={LON})")

    if not candidates:
        print("No likely snow found in the available forecast range.")
        print("========================================")
        return

    t_first, temp_first, precip_first, snow_first, pop_first = candidates[0]

    print(f"First likely snow time (UTC): {t_first}")
    print(f"Temperature: {temp_first:.1f} °C")
    print(f"Precipitation: {precip_first:.1f} (unit as per Open-Meteo)")
    print(f"Snowfall: {snow_first:.1f} (unit as per Open-Meteo)")
    print(f"Precipitation probability: {pop_first:.0f} %")
    print("========================================")


def find_next_snow_yr(
    df: pd.DataFrame,
    temp_threshold: float = 1.5,
    precip_threshold: float = 0.1,
) -> None:
    """Scan the merged dataframe using Yr/MET columns and report the first
    time where Yr thinks it is likely to snow at the configured location.
    """
    df = df.sort_values("time").reset_index(drop=True)

    if "yr_temp" not in df.columns:
        print("\n=== Snow detector (Yr/MET) ===")
        print("No Yr/MET data available; skipping.")
        print("========================================")
        return

    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    candidates = []

    for _, row in df.iterrows():
        t = row["time"]
        if t < now:
            continue

        temp_val = row.get("yr_temp", np.nan)
        precip_val = row.get("yr_precip", np.nan)
        prob_snow_val = row.get("yr_prob_snow", np.nan)

        if pd.isna(temp_val):
            continue

        temp = float(temp_val)
        precip = float(precip_val) if not pd.isna(precip_val) else 0.0
        prob_snow = float(prob_snow_val) if not pd.isna(prob_snow_val) else None

        is_cold_enough = temp <= temp_threshold
        has_precip = precip >= precip_threshold
        high_prob_snow = prob_snow is not None and prob_snow >= 50.0

        if is_cold_enough and (has_precip or high_prob_snow):
            candidates.append((t, temp, precip, prob_snow))

    print("\n=== Snow detector (Yr/MET) ===")
    print(f"Location: {PLACE_NAME} (lat={LAT}, lon={LON})")

    if not candidates:
        print("No likely snow found in the available forecast range.")
        print("========================================")
        return

    t_first, temp_first, precip_first, prob_snow_first = candidates[0]

    print(f"First likely snow time (UTC) [Yr]: {t_first}")
    print(f"Temperature (Yr): {temp_first:.1f} °C")
    print(f"Precipitation (Yr): {precip_first:.1f}")
    if prob_snow_first is not None:
        print(f"Probability of snow (Yr): {prob_snow_first:.0f} %")
    print("========================================")


# ===== MAIN =====


def main():
    # 1. Fetch forecast from Open-Meteo
    df = fetch_open_meteo_df()

    # 2. Enrich with Yr/MET forecast features
    df = add_yr_features(df)

    # 3. For multiple horizons, train models and print predictions
    horizons = [3, 6, 12, 24]
    for h in horizons:
        print(f"\n##### {h}h AHEAD MODEL #####")
        df_sup = make_supervised(df, horizon_hours=h)
        model = train_model(df_sup, model_path=f"yr_weather_model_{h}h.pkl", horizon_hours=h)
        predict_for_horizon(model, df, horizon_hours=h)

    # 5. Detect when it is likely to snow at your coordinates (Open-Meteo-based)
    find_next_snow(df)

    # 6. Also report when Yr/MET thinks it will snow
    find_next_snow_yr(df)


if __name__ == "__main__":
    main()