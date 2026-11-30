# 🌊 Personal Surf-Quality Forecast — Herzliya

**Can a model learn one surfer's personal taste in waves, and predict how they'd rate the next 7 days?**

This project turns raw marine and weather forecasts into a personal 1–10 surf score for every hour of the coming week, trained only on sessions I logged and rated myself.

---

## The problem
Public surf forecasts show wave height, period and wind, but whether a session is *good* depends on the surfer. The same 1 m swell can be perfect for one person and too small for another.
The same question shows up in business as predicting customer satisfaction from conditions the customer doesn't control.

## Data
| Source | What | How |
|---|---|---|
| **My session log** | 50 rated sessions (Sep 2021 – Nov 2026), 2 spots | Logged in-app; older sessions **backfilled from WhatsApp messages** and matched to historical conditions |
| **Open-Meteo Marine API** | Wave height / period / direction, wind-wave height, sea level | Hourly, historical and 7-day forecast |
| **Open-Meteo Weather API** | Wind speed / direction / gusts (knots) | Hourly, historical and 7-day forecast |

## Feature engineering
The model uses 14 features: the raw measurements plus these engineered ones.

- **Wave energy** = height² × period. Separates short-period wind chop from real groundswell of the same height.
- **Degrees off optimal**: angular distance (0–180°) between the swell direction and each spot's ideal direction, wrap-around safe.
- **Mixed-swell penalty**: wind-wave / primary-wave ratio, a measure of how messy the sea is.
- **3-hour swell trend**: whether the swell is building or dropping.
- **Hour of day and Israeli weekend (Fri–Sat)**: stand-ins for crowds and morning glass.
- **Beach**: one-hot encoded.

## Model & evaluation
- **Random Forest Regressor** (300 trees, max depth 8). Chosen because it works on small data, captures interactions (big waves are only good when the wind is light), handles missing values and is interpretable.
- Retrains automatically whenever a new session is logged.
- **Evaluation: repeated 5-fold cross-validation (5×5 = 25 folds).** With only 50 rows, a single 80/20 split is too noisy.

| | MAE (points on a 1–10 scale) |
|---|---|
| Baseline: always predict my average score | **2.70** |
| Random Forest (cross-validated) | **1.26** |

The model roughly **halves the error** compared with the naive baseline.

## Key insights
- **Wave size and energy drive ~78% of the model's decisions.** On the Mediterranean, the first question is "is there a wave at all?". Wind, direction and tide only fine-tune the score.
- Beach identity adds almost no signal. The two logged spots are close neighbours, so conditions, not location, explain the score.

## Limitations & next steps
- Small personal dataset (50 sessions); one spot (Accadia) has no logged sessions yet.
- Wind direction is fed in as raw degrees (359° and 1° look far apart). Next step: sin/cos encoding or an onshore/offshore feature.
- Tree models can't extrapolate beyond the conditions seen in training.
- Planned: SQL analysis queries over the sessions table and an EDA notebook.

## App
Built with **Streamlit**: a 7-day × hourly colour-coded forecast matrix, hourly drill-down charts (Plotly), a wind-direction beach map (pydeck), and an optional natural-language surf report written by Claude from the predicted score. The LLM only phrases the report; it doesn't change the score.

## Storage
Rated sessions are stored in a **Postgres database (Supabase)** through SQLAlchemy. On first run the app creates the `surf_sessions` table with SQL and seeds it from the CSV; new sessions are written with `to_sql` and read back with `read_sql`. Without a database URL it falls back to the local CSV.

## Project structure
```
surf_app.py            # Streamlit UI (entry point)
data_handler.py        # Open-Meteo API calls, feature engineering, Postgres/CSV storage
model_engine.py        # Preprocessing, Random Forest training + CV, prediction, LLM prompt
charts.py              # Plotly figures
wind_map_component.py  # Beach map with wind arrow
styles.py              # Theme / CSS
fetch_data.py          # One-off script: backfill historical conditions for logged sessions
my_sessions_herzliya.csv  # The rated session dataset
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run surf_app.py
```
Optional settings in `.streamlit/secrets.toml`:
- `[database] url = "postgresql://..."` (or the `SURF_DB_URL` environment variable) to store sessions in Postgres instead of the CSV.
- `ANTHROPIC_API_KEY` for AI-written reports.
