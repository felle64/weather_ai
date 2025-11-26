# yr_weather_ai.py
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
import requests
import schedule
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


def fetch_open_meteo_historical_df(
    lat: float = LAT,
    lon: float = LON,
    start_date: dt.datetime = None,
    end_date: dt.datetime = None,
    days_back: int = 365,
) -> pd.DataFrame:
    """Fetch historical hourly weather data from Open-Meteo Historical Weather API.
    
    Args:
        lat: Latitude
        lon: Longitude
        start_date: Start date for historical data (if None, uses days_back from today)
        end_date: End date for historical data (if None, uses yesterday)
        days_back: Number of days to go back if start_date not specified (default: 365 = 1 year)
    
    Returns:
        DataFrame with same structure as fetch_open_meteo_df
    """
    if end_date is None:
        end_date = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(days=1)
    
    if start_date is None:
        start_date = end_date - dt.timedelta(days=days_back)
    
    # Ensure dates are timezone-naive
    if start_date.tzinfo is not None:
        start_date = start_date.replace(tzinfo=None)
    if end_date.tzinfo is not None:
        end_date = end_date.replace(tzinfo=None)
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,snowfall",
        "timezone": "UTC",
    }
    
    print(f"[INFO] Fetching Open-Meteo historical data from {start_date.date()} to {end_date.date()}")
    
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        print(f"[WARN] Failed to fetch Open-Meteo historical data: {e}")
        return pd.DataFrame()
    
    data = resp.json()
    hourly = data.get("hourly", {})
    times = hourly.get("time")
    temps = hourly.get("temperature_2m")
    hums = hourly.get("relative_humidity_2m")
    precips = hourly.get("precipitation")
    snows = hourly.get("snowfall")
    
    if not times or temps is None:
        print("[WARN] Open-Meteo historical response missing expected hourly data.")
        return pd.DataFrame()
    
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
        
        # Historical data doesn't have precipitation_probability, set to NaN
        pop = np.nan
        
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
    print(f"[INFO] Open-Meteo historical dataframe built with {len(df)} rows")
    return df


def load_all_open_meteo_data(
    lat: float = LAT,
    lon: float = LON,
    include_historical: bool = True,
    historical_days: int = 365,
) -> pd.DataFrame:
    """Load all Open-Meteo data: historical + current forecast.
    
    Args:
        lat: Latitude
        lon: Longitude
        include_historical: Whether to fetch historical data
        historical_days: Number of days of historical data to fetch (default: 365 = 1 year)
    
    Returns:
        Combined DataFrame with historical and forecast data
    """
    # Fetch current forecast
    df_forecast = fetch_open_meteo_df(lat=lat, lon=lon)
    
    if not include_historical:
        return df_forecast
    
    # Fetch historical data
    df_historical = fetch_open_meteo_historical_df(
        lat=lat,
        lon=lon,
        days_back=historical_days,
    )
    
    if df_historical.empty:
        print("[WARN] No historical Open-Meteo data available")
        return df_forecast
    
    # Combine: historical data up to yesterday, forecast for future
    # Remove any overlap (prioritize forecast for recent dates)
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    yesterday = now - dt.timedelta(days=1)
    
    # Filter historical to only include data up to yesterday
    df_historical = df_historical[df_historical["time"] <= yesterday]
    
    # Combine dataframes
    df_combined = pd.concat([df_historical, df_forecast], ignore_index=True)
    df_combined = df_combined.sort_values("time")
    
    # Remove duplicates by time, keeping the last (forecast) entry
    df_combined = df_combined.drop_duplicates(subset=["time"], keep="last")
    df_combined = df_combined.reset_index(drop=True)
    
    print(f"[INFO] Combined Open-Meteo data: {len(df_combined)} total rows ({len(df_historical)} historical + {len(df_forecast)} forecast)")
    return df_combined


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


def load_historical_yr_data(
    data_dir: str = "data",
    lat: float = LAT,
    lon: float = LON,
) -> pd.DataFrame:
    """Load historical Yr/MET data from JSON files in the data directory.
    
    Scans the data directory for JSON files matching the pattern
    lat*lon*altitude*_compact.json and extracts timeseries data.
    
    Returns a DataFrame with the same structure as fetch_yr_df:
      - time
      - yr_temp
      - yr_precip
      - yr_prob_snow
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"[WARN] Data directory {data_dir} does not exist. Returning empty DataFrame.")
        return pd.DataFrame()
    
    # Find all JSON files matching the pattern
    pattern = f"lat*lon*altitude*_compact.json"
    json_files = list(data_path.glob(pattern))
    
    if not json_files:
        print(f"[INFO] No historical Yr data files found in {data_dir}")
        return pd.DataFrame()
    
    all_records: List[dict] = []
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                file_data = json.load(f)
            
            # Handle both direct API response format and wrapped format
            if "data" in file_data:
                data = file_data["data"]
            else:
                data = file_data
            
            timeseries = data.get("properties", {}).get("timeseries", [])
            if not timeseries:
                continue
            
            for ts in timeseries:
                t_str = ts.get("time")
                if not t_str:
                    continue
                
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
                all_records.append(rec)
        
        except Exception as e:
            print(f"[WARN] Failed to load {json_file}: {e}")
            continue
    
    if not all_records:
        print("[INFO] No usable historical Yr records found.")
        return pd.DataFrame()
    
    df_historical = pd.DataFrame(all_records)
    
    # Remove duplicates by timestamp, keeping the most recent entry
    df_historical = df_historical.sort_values("time").drop_duplicates(subset=["time"], keep="last")
    df_historical = df_historical.reset_index(drop=True)
    
    print(f"[INFO] Loaded {len(df_historical)} historical Yr records from {len(json_files)} files")
    return df_historical


def save_yr_response(
    response_data: dict,
    data_dir: str = "data",
    lat: float = LAT,
    lon: float = LON,
    altitude: int = 20,
) -> str:
    """Save Yr API response to a JSON file in the data directory.
    
    Filename format: lat{lat}lon{lon}altitude{alt}_compact.json
    If file exists, appends timestamp to avoid overwriting.
    
    Returns the path to the saved file.
    """
    data_path = Path(data_dir)
    data_path.mkdir(exist_ok=True)
    
    # Generate filename
    filename = f"lat{lat:.4f}lon{lon:.4f}altitude{altitude}_compact.json"
    filepath = data_path / filename
    
    # If file exists, append timestamp to avoid overwriting
    if filepath.exists():
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"lat{lat:.4f}lon{lon:.4f}altitude{altitude}_{timestamp}_compact.json"
        filepath = data_path / filename
    
    # Save the response data
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(response_data, f, indent=2)
        print(f"[INFO] Saved Yr response to {filepath}")
        return str(filepath)
    except Exception as e:
        print(f"[WARN] Failed to save Yr response: {e}")
        return ""


def load_all_yr_data(
    lat: float = LAT,
    lon: float = LON,
    data_dir: str = "data",
) -> pd.DataFrame:
    """Load all Yr data: historical from JSON files + current from API.
    
    Combines historical data with current forecast data.
    For overlapping timestamps, prioritizes current data.
    
    Returns a unified DataFrame with all Yr data.
    """
    # Load historical data
    df_historical = load_historical_yr_data(data_dir=data_dir, lat=lat, lon=lon)
    
    # Fetch current data
    url = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
    params = {
        "lat": lat,
        "lon": lon,
    }
    headers = {
        "User-Agent": YR_USER_AGENT,
    }
    
    response_data = None
    df_current = pd.DataFrame()
    
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        response_data = resp.json()
        
        # Save the response for future historical use
        save_yr_response(response_data, data_dir=data_dir, lat=lat, lon=lon)
        
        # Parse current data
        timeseries = response_data.get("properties", {}).get("timeseries", [])
        if timeseries:
            records: List[dict] = []
            for ts in timeseries:
                t_str = ts.get("time")
                if not t_str:
                    continue
                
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
            
            if records:
                df_current = pd.DataFrame(records)
                print(f"[INFO] Fetched {len(df_current)} current Yr records")
    
    except Exception as e:
        print(f"[WARN] Failed to fetch current Yr data: {e}")
    
    # Combine historical and current data
    if df_historical.empty and df_current.empty:
        print("[WARN] No Yr data available (historical or current)")
        return pd.DataFrame()
    
    if df_historical.empty:
        return df_current.sort_values("time").reset_index(drop=True)
    
    if df_current.empty:
        return df_historical.sort_values("time").reset_index(drop=True)
    
    # Combine: prioritize current data for overlapping timestamps
    df_combined = pd.concat([df_historical, df_current], ignore_index=True)
    df_combined = df_combined.sort_values("time")
    
    # Remove duplicates, keeping the last (current) entry
    df_combined = df_combined.drop_duplicates(subset=["time"], keep="last")
    df_combined = df_combined.reset_index(drop=True)
    
    print(f"[INFO] Combined Yr data: {len(df_combined)} total records ({len(df_historical)} historical + {len(df_current)} current)")
    return df_combined


def add_yr_features(
    df: pd.DataFrame,
    lat: float = LAT,
    lon: float = LON,
    data_dir: str = "data",
) -> pd.DataFrame:
    """Enrich the Open-Meteo dataframe with Yr/MET forecast features.

    Uses historical data from JSON files and current API data.
    Adds columns:
      - yr_temp
      - yr_precip
      - yr_prob_snow
    matched by nearest timestamp (within 1 hour).
    """
    df_yr = load_all_yr_data(lat=lat, lon=lon, data_dir=data_dir)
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


def make_supervised_snow(
    df: pd.DataFrame,
    horizon_hours: int = 3,
) -> pd.DataFrame:
    """
    For each row, find the snow probability/amount horizon_hours into the future
    and store as 'target_snow'.
    
    Uses yr_prob_snow if available, otherwise falls back to yr_precip.
    We find the next row where time >= current_time + horizon_hours.
    """
    df = df.copy()
    
    if "yr_prob_snow" not in df.columns and "yr_precip" not in df.columns:
        print("[WARN] No Yr snow data available (yr_prob_snow or yr_precip). Cannot create snow targets.")
        return pd.DataFrame()
    
    times = df["time"].values
    
    # Use yr_prob_snow if available, otherwise use yr_precip as proxy
    if "yr_prob_snow" in df.columns:
        snow_values = df["yr_prob_snow"].values
    else:
        snow_values = df["yr_precip"].values
    
    target = np.full(len(df), np.nan)
    horizon = pd.Timedelta(hours=horizon_hours)
    
    j = 0
    for i in range(len(df)):
        t0 = times[i]
        # move j forward until we reach t0 + horizon
        while j < len(df) and (times[j] - t0) < horizon:
            j += 1
        if j < len(df):
            target[i] = snow_values[j]
    
    df["target_snow"] = target
    df = df.dropna(subset=["target_snow"]).reset_index(drop=True)
    print(f"[INFO] Supervised snow rows after horizon {horizon_hours}h: {len(df)}")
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


def train_snow_model(
    df: pd.DataFrame,
    model_path: str = "yr_weather_model_snow.pkl",
    horizon_hours: int = 3,
) -> RandomForestRegressor:
    """
    Train a RandomForestRegressor to predict target_snow from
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
    y = df["target_snow"]
    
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
    
    # Determine if this is probability or amount based on values
    if y.max() <= 100 and y.min() >= 0:
        print(f"[INFO] MAE ({horizon_hours}h ahead) on hold-out: {mae:.2f} % (snow probability)")
    else:
        print(f"[INFO] MAE ({horizon_hours}h ahead) on hold-out: {mae:.2f} (snow amount)")
    
    joblib.dump(model, model_path)
    print(f"[INFO] Saved snow model to {model_path}")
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


def run_training_job(include_historical: bool = True, historical_days: int = 365):
    """Wrapper function for scheduled training."""
    print(f"\n{'='*60}")
    print(f"[AUTO] Starting scheduled training at {dt.datetime.now()}")
    if include_historical:
        print(f"[AUTO] Fetching {historical_days} days of historical data")
    print(f"{'='*60}\n")
    try:
        main(include_historical=include_historical, historical_days=historical_days)
        print(f"\n[AUTO] Training completed successfully at {dt.datetime.now()}")
    except Exception as e:
        print(f"\n[AUTO] Training failed: {e}")
        import traceback
        traceback.print_exc()


def main(
    include_historical: bool = True,
    historical_days: int = 365,
):
    """Main training function.
    
    Args:
        include_historical: Whether to fetch historical data from Open-Meteo (default: True)
        historical_days: Number of days of historical data to fetch (default: 365 = 1 year)
    """
    # 1. Fetch Open-Meteo data (historical + forecast)
    df = load_all_open_meteo_data(
        include_historical=include_historical,
        historical_days=historical_days,
    )

    # 2. Enrich with Yr/MET forecast features (includes historical data loading and saving)
    df = add_yr_features(df)

    # 3. For multiple horizons, train temperature and snow models and print predictions
    horizons = [3, 6, 12, 24]
    for h in horizons:
        print(f"\n##### {h}h AHEAD TEMPERATURE MODEL #####")
        df_sup = make_supervised(df, horizon_hours=h)
        if not df_sup.empty:
            model = train_model(df_sup, model_path=f"yr_weather_model_{h}h.pkl", horizon_hours=h)
            predict_for_horizon(model, df, horizon_hours=h)
        else:
            print(f"[WARN] Not enough data for {h}h temperature model")
        
        print(f"\n##### {h}h AHEAD SNOW MODEL #####")
        df_sup_snow = make_supervised_snow(df, horizon_hours=h)
        if not df_sup_snow.empty:
            snow_model = train_snow_model(df_sup_snow, model_path=f"yr_weather_model_snow_{h}h.pkl", horizon_hours=h)
            print(f"[INFO] Snow prediction model trained for {h}h horizon")
        else:
            print(f"[WARN] Not enough snow data for {h}h snow model")

    # 4. Detect when it is likely to snow at your coordinates (Open-Meteo-based)
    find_next_snow(df)

    # 5. Also report when Yr/MET thinks it will snow
    find_next_snow_yr(df)


if __name__ == "__main__":
    # Parse command-line arguments
    include_historical = True
    historical_days = 365  # Default: 1 year
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--schedule":
            # Run on a schedule
            print("[INFO] Starting scheduled training mode...")
            print("[INFO] Training will run daily at 02:00 UTC")
            
            # Check for historical data arguments
            if "--no-historical" in sys.argv:
                include_historical = False
                print("[INFO] Historical data fetching disabled")
            elif "--historical-days" in sys.argv:
                idx = sys.argv.index("--historical-days")
                if idx + 1 < len(sys.argv):
                    try:
                        historical_days = int(sys.argv[idx + 1])
                        print(f"[INFO] Will fetch {historical_days} days of historical data")
                    except ValueError:
                        print("[WARN] Invalid historical-days value, using default (365)")
            
            print("[INFO] Press Ctrl+C to stop\n")
            
            # Schedule training daily at 2 AM UTC
            schedule.every().day.at("02:00").do(
                lambda: run_training_job(include_historical=include_historical, historical_days=historical_days)
            )
            
            # Also run once immediately
            run_training_job(include_historical=include_historical, historical_days=historical_days)
            
            # Keep running
            try:
                while True:
                    schedule.run_pending()
                    time.sleep(60)  # Check every minute
            except KeyboardInterrupt:
                print("\n[AUTO] Stopping scheduled training...")
        elif sys.argv[1] == "--no-historical":
            include_historical = False
            main(include_historical=False)
        elif sys.argv[1] == "--historical-days" and len(sys.argv) > 2:
            try:
                historical_days = int(sys.argv[2])
                print(f"[INFO] Fetching {historical_days} days of historical data")
                main(include_historical=True, historical_days=historical_days)
            except ValueError:
                print("[ERROR] Invalid historical-days value. Must be a number.")
                sys.exit(1)
        else:
            print("Usage:")
            print("  python yr_weather_ai.py                    # Run once with 1 year historical data")
            print("  python yr_weather_ai.py --no-historical    # Run once without historical data")
            print("  python yr_weather_ai.py --historical-days N  # Run once with N days historical data")
            print("  python yr_weather_ai.py --schedule          # Run on schedule (daily at 2 AM UTC)")
            print("  python yr_weather_ai.py --schedule --historical-days N  # Schedule with N days")
            sys.exit(1)
    else:
        # Run once immediately (default behavior: 1 year historical data)
        main(include_historical=include_historical, historical_days=historical_days)