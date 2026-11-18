"""
data_handler.py
================
All data-layer concerns for the Herzliya surf app:

- Static spot reference data (lat/lon, optimal swell direction per spot).
- Feature-engineering helpers shared by the session-logging and forecast
  paths (wave energy, degrees off optimal, mixed-swell penalty, hour/weekend
  extraction).
- Session storage: Postgres (Supabase) when configured, else a local CSV
  with schema migration.
- Open-Meteo Marine + Weather API calls (historical point lookups for
  logging, and the rolling 7-day forecast used by the dashboard).

Nothing in this module is Streamlit-UI or ML-specific; it only fetches and
shapes data. `@st.cache_data` is kept on `fetch_upcoming_forecast` since
that caching is a data-fetching concern, not a UI concern.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st


# ---------------------------------------------------------------------------
# Herzliya spot reference data
# ---------------------------------------------------------------------------
# lat/lon = the Open-Meteo forecast grid point (offshore; used for all data).
# map_lat/map_lon = the actual waterline, used ONLY to draw the beach map.
HERZLIYA_SPOTS = {
    "Herzliya Marina": {
        "hebrew": "הרצליה - מרינה",
        "lat": 32.1656,
        "lon": 34.7847,
        "map_lat": 32.1656,
        "map_lon": 34.7967,
        "optimal_swell_direction": 270.0,
    },
    "Herzliya Zvulun": {
        "hebrew": "הרצליה - זבולון",
        "lat": 32.1738,
        "lon": 34.7936,
        "map_lat": 32.1738,
        "map_lon": 34.7999,
        "optimal_swell_direction": 270.0,
    },
    "Herzliya Accadia": {
        "hebrew": "הרצליה - אכדיה",
        "lat": 32.1780,
        "lon": 34.7963,
        "map_lat": 32.1780,
        "map_lon": 34.8011,
        "optimal_swell_direction": 265.0,
    },
}
SPOT_KEYS = list(HERZLIYA_SPOTS.keys())
SPOT_HEBREW_TO_ENGLISH = {v["hebrew"]: k for k, v in HERZLIYA_SPOTS.items()}

# Portable path: by default the CSV lives next to this file, so the app works
# from any folder / on any server. Override with the SURF_CSV_PATH env var.
CSV_PATH = os.environ.get(
    "SURF_CSV_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_sessions_herzliya.csv"),
)

# Full schema, in order. This is the single source of truth: both the CSV
# migration function and the model feature list are derived from it.
CSV_COLUMNS = [
    "date",
    "hour",
    "beach_name",
    "wave_height",
    "wave_period",
    "wave_direction",
    "wind_speed",
    "wind_direction",
    "wind_gusts",
    "tide",
    "wave_energy",
    "swell_trend_3h",
    "mixed_swell_penalty",
    "degrees_off_optimal",
    "hour_of_day",
    "is_weekend",
    "my_score",
]

MARINE_API_URL = "https://marine-api.open-meteo.com/v1/marine"
WEATHER_API_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "Asia/Jerusalem"

# Israel's weekend is Friday-Saturday. Python's Monday=0 ... Sunday=6, so
# Friday=4, Saturday=5.
ISRAELI_WEEKEND_WEEKDAYS = {4, 5}

# One shared HTTP session -> TCP/TLS connections to Open-Meteo are reused
# instead of re-handshaking on every request.
_HTTP = requests.Session()


# ---------------------------------------------------------------------------
# Resilient HTTP: Open-Meteo is free and shared. On Streamlit Cloud many apps
# share the same outgoing IP, so short "429 Too Many Requests" bursts and slow
# responses happen. Retry those a few times with a growing pause before giving
# up, instead of failing on the first hiccup.
# ---------------------------------------------------------------------------
_RETRY_STATUS = {429, 500, 502, 503, 504}


def _get_json(url: str, params: dict, attempts: int = 4, timeout: int = 20) -> dict:
    for attempt in range(attempts):
        last_try = attempt == attempts - 1
        try:
            resp = _HTTP.get(url, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError):
            if last_try:
                raise
            time.sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code in _RETRY_STATUS and not last_try:
            retry_after = resp.headers.get("Retry-After", "") if hasattr(resp, "headers") else ""
            wait = float(retry_after) if retry_after.isdigit() else 1.5 * (attempt + 1)
            time.sleep(min(wait, 8.0))
            continue
        resp.raise_for_status()
        return resp.json()
    raise requests.RequestException("Open-Meteo: no response")  # not reached


def describe_fetch_error(exc: Exception) -> str:
    """Short Hebrew explanation of why the forecast could not be fetched."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return "Open-Meteo חוסם זמנית בגלל עומס בקשות (429). בדרך כלל זה עובר תוך כמה דקות."
    if status is not None and status >= 500:
        return f"השרת של Open-Meteo מחזיר שגיאה ({status}). כנראה תקלה זמנית אצלם."
    if status is not None:
        return f"Open-Meteo החזיר שגיאה {status}."
    if isinstance(exc, requests.Timeout):
        return "Open-Meteo לא ענה בזמן (timeout)."
    if isinstance(exc, requests.ConnectionError):
        return "אין חיבור ל-Open-Meteo כרגע."
    return f"שגיאה בשליפה: {type(exc).__name__}"


# ---------------------------------------------------------------------------
# Feature engineering helpers (shared by both the logging and forecast paths)
# ---------------------------------------------------------------------------
def compute_degrees_off_optimal(wave_direction, optimal_direction) -> np.ndarray:
    """
    Absolute angular distance (0-180 degrees) between the actual
    wave_direction and a given optimal direction for the spot.
    """
    wave_direction = np.asarray(wave_direction, dtype=float)
    optimal_direction = np.asarray(optimal_direction, dtype=float)
    return np.abs((wave_direction - optimal_direction + 180) % 360 - 180)


def compute_wave_energy(wave_height, wave_period) -> np.ndarray:
    """
    wave_energy = wave_height^2 * wave_period

    A simple (non-physically-calibrated, but directionally correct) proxy
    for how much power is actually in the wave -- a tall, short-period
    wind-chop wave and a tall, long-period groundswell can have the same
    height but very different energy and "feel".
    """
    wave_height = np.asarray(wave_height, dtype=float)
    wave_period = np.asarray(wave_period, dtype=float)
    return (wave_height ** 2) * wave_period


def compute_mixed_swell_penalty(wind_wave_height, wave_height, epsilon: float = 0.05) -> np.ndarray:
    """
    Ratio of the secondary wind-wave component to the primary wave height.
    Higher values mean more wind-chop is mixed into the wave -- messier,
    less organized conditions -- even if the primary wave height/period
    looks good on paper. Clipped to keep it well-behaved when wave_height
    is very small.
    """
    wave_height = np.asarray(wave_height, dtype=float)
    wind_wave_height = np.asarray(wind_wave_height, dtype=float)
    return np.clip(wind_wave_height / (wave_height + epsilon), 0.0, 3.0)


def compute_hour_of_day_and_weekend(timestamps):
    """
    Extract hour_of_day (0-23) and is_weekend (0/1, Israeli Fri-Sat weekend)
    from a Series/array of timestamps (strings or datetimes).

    Returns (hour_of_day, is_weekend) as numpy arrays.
    """
    ts = pd.to_datetime(pd.Series(timestamps))
    hour_of_day = ts.dt.hour.to_numpy()
    is_weekend = ts.dt.weekday.isin(ISRAELI_WEEKEND_WEEKDAYS).astype(int).to_numpy()
    return hour_of_day, is_weekend


# ---------------------------------------------------------------------------
# 1. CSV storage + schema migration
# ---------------------------------------------------------------------------
def ensure_csv_schema(path: str = CSV_PATH) -> None:
    """
    Guarantee the sessions CSV exists and matches CSV_COLUMNS exactly.

    - If the file doesn't exist: create it fresh with the correct headers.
    - If it exists but is literally empty (no header row): recreate it.
    - If it exists with a *different* set/order of columns (e.g. from the
      previous version of this app, before wave_energy / tide / etc. were
      added): back up the old file to `<path>.bak` (once) and migrate the
      data into the new schema, filling any newly-added columns with NaN
      rather than silently discarding historical sessions.
    """
    if not os.path.exists(path):
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(path, index=False)
        return

    try:
        existing_df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(path, index=False)
        return

    if list(existing_df.columns) == CSV_COLUMNS:
        return  # already up to date, nothing to do

    backup_path = f"{path}.bak"
    if not os.path.exists(backup_path):
        existing_df.to_csv(backup_path, index=False)

    migrated_df = existing_df.reindex(columns=CSV_COLUMNS)
    migrated_df.to_csv(path, index=False)


@st.cache_data(max_entries=4, show_spinner=False)
def _read_sessions_cached(path: str, mtime: float, size: int) -> pd.DataFrame:
    # NOTE: mtime/size must NOT start with "_" -- Streamlit excludes
    # underscore-prefixed arguments from the cache key, which made the cache
    # ignore file changes and keep serving the old sessions.
    ensure_csv_schema(path)
    return pd.read_csv(path)


def _load_sessions_csv(path: str = CSV_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        ensure_csv_schema(path)
    stat = os.stat(path)
    return _read_sessions_cached(path, stat.st_mtime, stat.st_size)


def _append_session_csv(row: dict, path: str = CSV_PATH) -> None:
    ensure_csv_schema(path)
    pd.DataFrame([row], columns=CSV_COLUMNS).to_csv(
        path, mode="a", header=False, index=False
    )


# ---------------------------------------------------------------------------
# 1b. Postgres storage (Supabase) -- used automatically when a database URL
#     is configured, so sessions logged on the live app survive restarts.
#
#     Configure in .streamlit/secrets.toml (locally) or in the app's Secrets
#     on Streamlit Cloud:
#
#         [database]
#         url = "postgresql://postgres.xxxx:PASSWORD@aws-0-...pooler.supabase.com:5432/postgres"
#
#     Without it, the app falls back to the local CSV exactly as before.
# ---------------------------------------------------------------------------
SESSIONS_TABLE = "surf_sessions"

_CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {SESSIONS_TABLE} (
    id                  BIGSERIAL PRIMARY KEY,
    date                DATE NOT NULL,
    hour                TEXT NOT NULL,
    beach_name          TEXT NOT NULL,
    wave_height         DOUBLE PRECISION,
    wave_period         DOUBLE PRECISION,
    wave_direction      DOUBLE PRECISION,
    wind_speed          DOUBLE PRECISION,
    wind_direction      DOUBLE PRECISION,
    wind_gusts          DOUBLE PRECISION,
    tide                DOUBLE PRECISION,
    wave_energy         DOUBLE PRECISION,
    swell_trend_3h      DOUBLE PRECISION,
    mixed_swell_penalty DOUBLE PRECISION,
    degrees_off_optimal DOUBLE PRECISION,
    hour_of_day         INTEGER,
    is_weekend          INTEGER,
    my_score            DOUBLE PRECISION NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""


def _database_url():
    """Postgres URL from Streamlit secrets ([database] url) or SURF_DB_URL."""
    url = None
    try:
        url = st.secrets["database"]["url"]
    except Exception:
        url = os.environ.get("SURF_DB_URL")
    if not url:
        return None
    # SQLAlchemy wants an explicit driver name.
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


def using_database() -> bool:
    return _database_url() is not None


@st.cache_resource(show_spinner=False)
def _engine(url: str):
    """One shared connection pool; creates the table and seeds it once."""
    from sqlalchemy import create_engine, text

    engine = create_engine(url, pool_pre_ping=True, pool_size=2, max_overflow=2)
    with engine.begin() as conn:
        conn.execute(text(_CREATE_TABLE_SQL))
        count = conn.execute(text(f"SELECT COUNT(*) FROM {SESSIONS_TABLE}")).scalar()

    # First run against an empty table: import the sessions from the CSV that
    # ships with the repo, so the model starts with the full history.
    if count == 0 and os.path.exists(CSV_PATH):
        seed_df = pd.read_csv(CSV_PATH).reindex(columns=CSV_COLUMNS)
        seed_df = seed_df.dropna(subset=["date", "hour", "beach_name", "my_score"])
        if not seed_df.empty:
            seed_df.to_sql(SESSIONS_TABLE, engine, if_exists="append", index=False)
    return engine


@st.cache_data(ttl=600, show_spinner=False)
def _load_sessions_db(url: str) -> pd.DataFrame:
    engine = _engine(url)
    cols = ", ".join(CSV_COLUMNS)
    df = pd.read_sql(f"SELECT {cols} FROM {SESSIONS_TABLE} ORDER BY date, hour", engine)
    df["date"] = df["date"].astype(str)
    return df


def _append_session_db(row: dict, url: str) -> None:
    engine = _engine(url)
    pd.DataFrame([row], columns=CSV_COLUMNS).to_sql(
        SESSIONS_TABLE, engine, if_exists="append", index=False
    )
    _load_sessions_db.clear()  # next load_sessions() sees the new row


# ---------------------------------------------------------------------------
# Public storage API (used by surf_app.py) -- picks DB or CSV automatically.
# ---------------------------------------------------------------------------
def load_sessions(path: str = CSV_PATH) -> pd.DataFrame:
    """
    Read all logged sessions: from Postgres when a database URL is
    configured, otherwise from the local CSV (cached on its mtime + size).
    """
    url = _database_url()
    if url:
        return _load_sessions_db(url)
    return _load_sessions_csv(path)


def append_session(row: dict, path: str = CSV_PATH) -> None:
    """Save one logged session to Postgres (if configured) or the CSV."""
    url = _database_url()
    if url:
        _append_session_db(row, url)
    else:
        _append_session_csv(row, path)


def storage_description() -> str:
    """Short label for the UI showing where sessions are stored."""
    return "מסד נתונים (Supabase)" if using_database() else f"קובץ: {CSV_PATH}"


# ---------------------------------------------------------------------------
# 2. Open-Meteo API calls
# ---------------------------------------------------------------------------
def _find_hourly_value(hourly_block: dict, target_timestamp: str, variable: str):
    """Look up a variable's value at an exact ISO timestamp in an hourly block."""
    times = hourly_block.get("time", [])
    values = hourly_block.get(variable, [])
    if target_timestamp not in times:
        return None
    idx = times.index(target_timestamp)
    if idx >= len(values):
        return None
    value = values[idx]
    return None if value is None else float(value)


def fetch_marine_conditions_with_trend(lat: float, lon: float, date_str: str, hour_str: str):
    """
    Fetch marine conditions (wave_height, wave_period, wave_direction,
    wind_wave_height, tide) at an exact date/hour, AND the wave_height from
    exactly 3 hours earlier (for swell_trend_3h) -- in a single API call
    spanning a 2-day window so the t-3 lookup is handled correctly even
    when it crosses midnight into the previous day.

    Returns a dict with keys:
        wave_height, wave_period, wave_direction, wind_wave_height, tide,
        wave_height_t_minus_3
    or None if the request failed or the target timestamp has no data.
    """
    target_dt = datetime.strptime(f"{date_str} {hour_str}", "%Y-%m-%d %H:%M")
    prior_dt = target_dt - timedelta(hours=3)

    start_date = min(target_dt.date(), prior_dt.date()).isoformat()
    end_date = target_dt.date().isoformat()

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wave_height,wave_period,wave_direction,wind_wave_height,sea_level_height_msl",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": TIMEZONE,
        "length_unit": "metric",
    }
    try:
        data = _get_json(MARINE_API_URL, params)
    except requests.RequestException:
        return None

    hourly = data.get("hourly")
    if not hourly:
        return None

    target_ts = target_dt.strftime("%Y-%m-%dT%H:%M")
    prior_ts = prior_dt.strftime("%Y-%m-%dT%H:%M")

    wave_height = _find_hourly_value(hourly, target_ts, "wave_height")
    wave_period = _find_hourly_value(hourly, target_ts, "wave_period")
    wave_direction = _find_hourly_value(hourly, target_ts, "wave_direction")
    wind_wave_height = _find_hourly_value(hourly, target_ts, "wind_wave_height")
    tide = _find_hourly_value(hourly, target_ts, "sea_level_height_msl")
    wave_height_t_minus_3 = _find_hourly_value(hourly, prior_ts, "wave_height")

    # Core wave fields are required; tide and wind_wave_height are "nice to
    # have". When missing they are stored as NaN (an empty CSV cell), NOT 0.0:
    # 0 would mean "mean sea level" / "perfectly clean wave", which is false
    # information the model would learn from. The RandomForest handles NaN.
    if None in (wave_height, wave_period, wave_direction):
        return None

    return {
        "wave_height": wave_height,
        "wave_period": wave_period,
        "wave_direction": wave_direction,
        "wind_wave_height": wind_wave_height if wind_wave_height is not None else np.nan,
        "tide": tide if tide is not None else np.nan,
        "wave_height_t_minus_3": wave_height_t_minus_3
        if wave_height_t_minus_3 is not None
        else wave_height,  # no earlier data available -> assume flat trend
    }


def fetch_wind_conditions(lat: float, lon: float, date_str: str, hour_str: str):
    """
    Fetch wind_speed_10m / wind_direction_10m / wind_gusts_10m (speed units
    in knots) from the Open-Meteo Forecast API for one specific date+hour.
    """
    target_timestamp = f"{date_str}T{hour_str}"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m",
        "wind_speed_unit": "kn",
        "start_date": date_str,
        "end_date": date_str,
        "timezone": TIMEZONE,
    }
    try:
        data = _get_json(WEATHER_API_URL, params)
    except requests.RequestException:
        return None

    hourly = data.get("hourly")
    if not hourly:
        return None

    wind_speed = _find_hourly_value(hourly, target_timestamp, "wind_speed_10m")
    wind_direction = _find_hourly_value(hourly, target_timestamp, "wind_direction_10m")
    wind_gusts = _find_hourly_value(hourly, target_timestamp, "wind_gusts_10m")

    if None in (wind_speed, wind_direction):
        return None

    return {
        "wind_speed": wind_speed,
        "wind_direction": wind_direction,
        "wind_gusts": wind_gusts if wind_gusts is not None else wind_speed,
    }


def fetch_session_conditions(lat: float, lon: float, date_str: str, hour_str: str):
    """
    Fetch marine (with 3h trend) and wind conditions for one logged session
    in parallel. Returns (marine_dict_or_None, wind_dict_or_None).
    """
    with ThreadPoolExecutor(max_workers=2) as pool:
        marine_future = pool.submit(fetch_marine_conditions_with_trend, lat, lon, date_str, hour_str)
        wind_future = pool.submit(fetch_wind_conditions, lat, lon, date_str, hour_str)
        return marine_future.result(), wind_future.result()


@st.cache_data(ttl=1800, max_entries=16, show_spinner=False)
def fetch_upcoming_forecast(lat: float, lon: float, forecast_days: int = 7) -> pd.DataFrame:
    """
    Fetch the upcoming hourly marine + wind forecast for a spot and merge
    them into a single DataFrame indexed by timestamp. Cached for 30
    minutes so repeated clicks don't hammer the API.

    Columns: timestamp, wave_height, wave_period, wave_direction,
    wind_wave_height, tide, wind_speed, wind_direction, wind_gusts
    """
    marine_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wave_height,wave_period,wave_direction,wind_wave_height,sea_level_height_msl",
        "forecast_days": forecast_days,
        "timezone": TIMEZONE,
    }
    wind_params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m",
        "wind_speed_unit": "kn",
        "forecast_days": forecast_days,
        "timezone": TIMEZONE,
    }

    def _get_hourly(url, params):
        return _get_json(url, params)["hourly"]

    # Marine + wind requests are independent -> run them in parallel.
    with ThreadPoolExecutor(max_workers=2) as pool:
        marine_future = pool.submit(_get_hourly, MARINE_API_URL, marine_params)
        wind_future = pool.submit(_get_hourly, WEATHER_API_URL, wind_params)
        marine_hourly = marine_future.result()
        wind_hourly = wind_future.result()

    marine_df = pd.DataFrame({"timestamp": marine_hourly["time"], "wave_height": marine_hourly["wave_height"]})
    marine_df["wave_period"] = marine_hourly["wave_period"]
    marine_df["wave_direction"] = marine_hourly["wave_direction"]
    marine_df["wind_wave_height"] = marine_hourly.get("wind_wave_height")
    marine_df["tide"] = marine_hourly.get("sea_level_height_msl")

    wind_df = pd.DataFrame({"timestamp": wind_hourly["time"], "wind_speed": wind_hourly["wind_speed_10m"]})
    wind_df["wind_direction"] = wind_hourly["wind_direction_10m"]
    wind_df["wind_gusts"] = wind_hourly.get("wind_gusts_10m")

    merged = pd.merge(marine_df, wind_df, on="timestamp", how="inner")

    # Core wave + wind fields are required; the rest get graceful defaults
    # rather than dropping otherwise-good rows.
    merged = merged.dropna(subset=["wave_height", "wave_period", "wave_direction", "wind_speed", "wind_direction"])
    merged["wind_wave_height"] = merged["wind_wave_height"].fillna(0.0)
    merged["tide"] = merged["tide"].fillna(0.0)
    merged["wind_gusts"] = merged["wind_gusts"].fillna(merged["wind_speed"])
    merged = merged.reset_index(drop=True)

    return merged
