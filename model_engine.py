"""
model_engine.py
================
All ML / prediction / LLM-report concerns for the Herzliya surf app:

- Feature preprocessing (one-hot encoding + column alignment).
- RandomForestRegressor training on logged sessions (`@st.cache_data`
  cached, same as before -- this is a model-training concern, not a UI
  concern, so the caching stays with the training function).
- Building the personal predicted score + the ready-to-send Claude prompt.
- The actual Claude API call used to turn that prompt into a live surf
  report.

Nothing here talks to Open-Meteo or the CSV directly -- it only consumes
already-fetched rows/DataFrames (see data_handler.py for that).
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, cross_val_score

try:
    import anthropic
    ANTHROPIC_SDK_AVAILABLE = True
except ImportError:
    anthropic = None
    ANTHROPIC_SDK_AVAILABLE = False


# Anthropic models currently available on the Claude API (July 2026).
# Sonnet 5 gives the best writing quality for a short creative report;
# Haiku 4.5 is faster/cheaper if you're calling this a lot.
LLM_MODEL_OPTIONS = {
    "Claude Sonnet 5 (מומלץ - איכות כתיבה גבוהה)": "claude-sonnet-5",
    "Claude Haiku 4.5 (מהיר וזול יותר)": "claude-haiku-4-5-20251001",
}


# ---------------------------------------------------------------------------
# 3. Preprocessing + model training (on real logged sessions only)
# ---------------------------------------------------------------------------
NUMERIC_FEATURE_COLUMNS = [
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
]
CATEGORICAL_FEATURE_COLUMNS = ["beach_name"]
# Compass bearings are circular: 1 and 359 degrees are almost the same
# direction, but as raw numbers they look 358 apart to the model. Each of
# these columns is replaced by its sin/cos pair, which puts the bearing on a
# unit circle where neighbouring directions really are close together.
CIRCULAR_FEATURE_COLUMNS = ["wave_direction", "wind_direction"]
MIN_ROWS_TO_TRAIN = 5
MIN_ROWS_FOR_CV_MAE = 10
CV_FOLDS = 5
CV_REPEATS = 5


def preprocess_features(df: pd.DataFrame, encoded_columns: list = None) -> pd.DataFrame:
    """
    One-hot encode beach_name, encode compass bearings as sin/cos pairs, and
    combine with the remaining numeric features.
    """
    numeric_part = df[NUMERIC_FEATURE_COLUMNS].copy()
    for col in CIRCULAR_FEATURE_COLUMNS:
        radians = np.deg2rad(numeric_part.pop(col).astype(float))
        numeric_part[f"{col}_sin"] = np.sin(radians)
        numeric_part[f"{col}_cos"] = np.cos(radians)
    beach_dummies = pd.get_dummies(df[CATEGORICAL_FEATURE_COLUMNS], prefix="beach")

    X = pd.concat([numeric_part, beach_dummies], axis=1)

    if encoded_columns is not None:
        X = X.reindex(columns=encoded_columns, fill_value=0)

    return X


@st.cache_data(max_entries=8, show_spinner=False)
def train_model(df: pd.DataFrame, random_state: int = 42):
    """
    Train a RandomForestRegressor on real logged sessions.

    Cached with @st.cache_data: Streamlit hashes the input DataFrame, so the
    model automatically retrains whenever the underlying CSV content
    changes (e.g. after logging a new session) but is reused otherwise.

    The final model is trained on ALL sessions. Accuracy (MAE) is estimated
    separately with repeated K-fold cross-validation: every session gets
    predicted by a model that never saw it, several times with different
    shuffles, and the errors are averaged. With only a few dozen sessions
    this is far more stable than a single random 80/20 split, whose ~10
    test rows made the number jump around after every new log.

    Returns (model, feature_columns, mae_or_None, importances_series).
    """
    X = preprocess_features(df)
    feature_columns = list(X.columns)
    y = df["my_score"]

    def make_model(n_estimators: int = 300) -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=8,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,  # train trees on all CPU cores -- results are identical
        )

    mae = None
    if len(df) >= MIN_ROWS_FOR_CV_MAE:
        cv = RepeatedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=random_state)
        scores = cross_val_score(
            # fewer trees per fold: the MAE estimate barely changes, CV is ~3x faster
            make_model(n_estimators=100), X, y, cv=cv, scoring="neg_mean_absolute_error"
        )
        mae = float(-scores.mean())

    model = make_model()
    model.fit(X, y)
    # Predictions are on small batches, where thread start-up costs more than
    # it saves -> predict single-threaded.
    model.set_params(n_jobs=None)

    importances = pd.Series(model.feature_importances_, index=feature_columns)
    # Fold each sin/cos pair back into one entry so the importance table
    # still shows a single "wave_direction" / "wind_direction" row.
    for col in CIRCULAR_FEATURE_COLUMNS:
        pair = [f"{col}_sin", f"{col}_cos"]
        importances[col] = importances[pair].sum()
        importances = importances.drop(pair)
    importances = importances.sort_values(ascending=False)

    return model, feature_columns, mae, importances


def _describe_direction(degrees: float) -> str:
    """Convert a compass bearing into a coarse cardinal direction label."""
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((degrees % 360) / 45 + 0.5) % 8
    return dirs[idx]


def predict_and_build_prompt(model, feature_columns: list, row: dict, spot_hebrew: str, tone: str) -> dict:
    """
    Predict the personal surf score for a single fully-engineered feature
    row, and build a ready-to-copy LLM prompt string that includes all the
    advanced context: wave energy, gusts, tide, crowd proxy, and the 3-hour
    swell trend.

    `row` must already contain every key in NUMERIC_FEATURE_COLUMNS plus
    "beach_name".

    Returns {"predicted_score": float, "llm_prompt": str}.
    """
    row_df = pd.DataFrame([row])
    X_new = preprocess_features(row_df, encoded_columns=feature_columns)
    predicted_score = round(float(model.predict(X_new)[0]), 1)

    wind_dir_label = _describe_direction(row["wind_direction"])
    wave_dir_label = _describe_direction(row["wave_direction"])

    trend = row["swell_trend_3h"]
    if trend > 0.05:
        trend_phrase = (
            f"The swell is actively building, up {abs(trend):.2f} m over the last 3 hours, "
            "making conditions dynamic!"
        )
    elif trend < -0.05:
        trend_phrase = (
            f"The swell is actively dropping, down {abs(trend):.2f} m over the last 3 hours, "
            "making conditions dynamic!"
        )
    else:
        trend_phrase = "The swell has been holding steady over the last 3 hours."

    is_weekend = bool(row["is_weekend"])
    hour_of_day = int(row["hour_of_day"])
    prime_hours = (6 <= hour_of_day <= 10) or (16 <= hour_of_day <= 19)
    if is_weekend and prime_hours:
        crowd_phrase = "It's a weekend during prime surf hours, so expect it to be crowded."
    elif is_weekend:
        crowd_phrase = "It's the weekend, so it may be busier than a weekday."
    elif prime_hours:
        crowd_phrase = "It's a weekday during popular surf hours, so there may be a light crowd."
    else:
        crowd_phrase = "It's an off-peak weekday hour, so it should be relatively quiet."

    mixed_swell_phrase = (
        "There's noticeable wind-chop mixed into the wave, so expect a messier, less organized shape."
        if row["mixed_swell_penalty"] > 0.4
        else "The wave is fairly clean, without much wind-chop mixed in."
    )

    llm_prompt = f"""You are writing a short, casual surf report for a friend.

Conditions at {spot_hebrew} (Herzliya, Israel) right now:
- Wave height: {row['wave_height']:.2f} m
- Wave period: {row['wave_period']:.1f} s
- Wave direction: {wave_dir_label} ({row['wave_direction']:.0f} degrees), \
which is {row['degrees_off_optimal']:.0f} degrees off this spot's optimal angle
- Wave energy (height^2 x period): {row['wave_energy']:.1f}
- Wind: {row['wind_speed']:.1f} knots from the {wind_dir_label} \
({row['wind_direction']:.0f} degrees), gusting to {row['wind_gusts']:.1f} knots
- Tide / sea level: {row['tide']:.2f} m above mean sea level
- {mixed_swell_phrase}
- {trend_phrase}
- {crowd_phrase}
- My personal predicted surf score for these conditions: {predicted_score}/10

Write a 3-5 sentence surf report in Hebrew.
Use a casual, stoked but chill tone, like a text message to a friend. Use light Hebrew surf slang (like גלאסי, סוול, ליין-אפ, פלטה, צ'ופי), but keep it natural and avoid cheesy puns.
Mention {spot_hebrew} naturally, note whether the wave direction is working in its favor, reference the swell trend and crowd expectation (based on the weekend/hour), and say whether it's worth paddling out. Reference the predicted score naturally."""

    return {"predicted_score": predicted_score, "llm_prompt": llm_prompt}


def call_claude_for_surf_report(prompt: str, api_key: str, model_id: str) -> str:
    """
    Send the generated surf-report prompt to the Claude API and return the
    plain-text response. Raises on any SDK/network/auth error so the caller
    can show a friendly Hebrew message.
    """
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model_id,
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    text_blocks = [block.text for block in message.content if getattr(block, "type", None) == "text"]
    return "\n".join(text_blocks).strip()
