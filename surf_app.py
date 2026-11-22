"""
Personalized Surf Condition Predictor -- Herzliya Edition (Advanced / v2)
==========================================================================

A Streamlit app focused exclusively on surf spots in Herzliya, Israel, with
advanced physical + temporal feature engineering on top of real Open-Meteo
marine and wind data:

- Combined wave_height / wave_period / wave_direction (Mediterranean fix --
  the enclosed, wind-sea-dominated Med is better represented by the
  combined wave model than by pure swell partitioning).
- wave_energy = wave_height^2 * wave_period (a simple proxy for how much
  power is actually in the wave, not just how tall it looks).
- swell_trend_3h: how much wave_height has changed over the last 3 hours,
  fetched via an explicit t-3 lookup for logged sessions and via
  `.shift(3)` on the continuous hourly forecast series.
- mixed_swell_penalty: how much wind-driven chop (wind_wave_height) is
  mixed into the primary wave, as a ratio -- a proxy for how "messy" vs.
  "clean" the wave shape will be.
- hour_of_day / is_weekend: simple proxies for the "crowd factor" (no crowd
  data exists, but time-of-day + weekend are decent stand-ins for Israel,
  whose weekend is Friday-Saturday).
- degrees_off_optimal: unchanged from the previous version -- how far the
  wave direction is from each spot's optimal angle.

This file is the Streamlit UI/page-layout entry point only. All data
fetching / CSV handling lives in data_handler.py, all ML training /
prediction / Claude-report generation lives in model_engine.py, and all
CSS/theme/metric-card styling lives in styles.py.

Run with:
    pip install streamlit pandas numpy scikit-learn requests plotly anthropic
    streamlit run surf_app.py

Data sources (free, no API key required):
    Marine:  https://marine-api.open-meteo.com/v1/marine
    Weather: https://api.open-meteo.com/v1/forecast

LLM report generation (optional, requires an Anthropic API key configured
via Streamlit secrets as ANTHROPIC_API_KEY):
    https://api.anthropic.com/v1/messages
"""

from datetime import datetime, date, time as dt_time, timedelta

import requests
import streamlit as st

from data_handler import (
    HERZLIYA_SPOTS,
    SPOT_KEYS,
    SPOT_HEBREW_TO_ENGLISH,
    CSV_PATH,
    ISRAELI_WEEKEND_WEEKDAYS,
    compute_degrees_off_optimal,
    compute_wave_energy,
    compute_mixed_swell_penalty,
    compute_hour_of_day_and_weekend,
    load_sessions,
    append_session,
    storage_description,
    fetch_session_conditions,
    fetch_upcoming_forecast,
    describe_fetch_error,
)
from model_engine import (
    LLM_MODEL_OPTIONS,
    MIN_ROWS_TO_TRAIN,
    preprocess_features,
    train_model,
    predict_and_build_prompt,
    call_claude_for_surf_report,
    anthropic,
    ANTHROPIC_SDK_AVAILABLE,
)
from charts import (
    PLOTLY_CONFIG,
    score_and_wave_figure,
    wind_figure,
    wind_relative_to_shore,
    compass_hebrew,
)
from wind_map_component import wind_map
from hour_slider_component import hour_slider
from styles import (
    TIER_STYLES,
    score_tier,
    get_theme,
    build_css,
    render_metric_card,
    flatten_html,
    chart_header,
)


# ---------------------------------------------------------------------------
# Israel time, always. Streamlit Cloud's servers run on UTC, so a plain
# datetime.now() there was 2 hours behind Herzliya (12:23 showed as 10:00),
# while the Open-Meteo forecast is in Israel time. Every "now"/"today" in the
# app goes through these two helpers.
# ---------------------------------------------------------------------------
try:
    from zoneinfo import ZoneInfo
    APP_TZ = ZoneInfo("Asia/Jerusalem")
except Exception:  # no tz database (e.g. Windows without the tzdata package)
    from datetime import timezone
    APP_TZ = timezone(timedelta(hours=2))


def _now() -> datetime:
    """Current Israel local time (naive, to match the forecast timestamps)."""
    return datetime.now(APP_TZ).replace(tzinfo=None)


def _today() -> date:
    return _now().date()


# ---------------------------------------------------------------------------
# Streamlit UI -- "Pro Dashboard" (dark / neon lime, prediction-first)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="חיזוי גלישה - הרצליה | Pro Dashboard",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones
)

# ---------------------------------------------------------------------------
# Scored forecast (cached)
#   Fetch + feature engineering + model prediction for a spot. Cached per
#   (spot, sessions data) for 30 minutes, so ordinary reruns
#   (day navigation, expanders...) reuse the result instead of recomputing.
#   The model is retrained/re-used via train_model's own cache, so a newly
#   logged session automatically yields new predictions.
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800, max_entries=16, show_spinner=False)
def build_scored_forecast(spot_key: str, sessions_df, forecast_days: int):
    spot = HERZLIYA_SPOTS[spot_key]
    forecast_df = fetch_upcoming_forecast(spot["lat"], spot["lon"], forecast_days=forecast_days)
    if forecast_df is None or forecast_df.empty:
        return forecast_df

    surf_model, trained_feature_columns, _, _ = train_model(sessions_df)
    forecast_df = forecast_df.copy()

    # --- Advanced feature engineering on the forecast series ----------------
    forecast_df["degrees_off_optimal"] = compute_degrees_off_optimal(
        forecast_df["wave_direction"], spot["optimal_swell_direction"]
    )
    forecast_df["wave_energy"] = compute_wave_energy(forecast_df["wave_height"], forecast_df["wave_period"])
    forecast_df["mixed_swell_penalty"] = compute_mixed_swell_penalty(
        forecast_df["wind_wave_height"], forecast_df["wave_height"]
    )
    # Time-series logic: 3-hour trend via .shift(3) on the continuous
    # hourly series (no gaps expected within a single Open-Meteo call).
    forecast_df["swell_trend_3h"] = (
        forecast_df["wave_height"] - forecast_df["wave_height"].shift(3)
    ).fillna(0.0)
    hour_of_day, is_weekend = compute_hour_of_day_and_weekend(forecast_df["timestamp"])
    forecast_df["hour_of_day"] = hour_of_day
    forecast_df["is_weekend"] = is_weekend
    forecast_df["beach_name"] = spot_key

    X_forecast = preprocess_features(forecast_df, encoded_columns=trained_feature_columns)
    forecast_df["predicted_score"] = surf_model.predict(X_forecast).round(1)
    return forecast_df


# ---------------------------------------------------------------------------
# Beach map + wind-direction arrow (detail view)
#   A fragment: moving the hour slider reruns ONLY this card, not the page.
# ---------------------------------------------------------------------------
@st.fragment
def render_wind_map(day_df, spot_key: str, spot_hebrew: str, theme: dict, is_today: bool):
    spot = HERZLIYA_SPOTS[spot_key]
    hours = list(day_df["hour_label"])
    if is_today and f"{_now().hour:02d}:00" in hours:
        default_hour = f"{_now().hour:02d}:00"
    else:  # another day -> open on that day's best predicted hour
        default_hour = day_df.loc[day_df["predicted_score"].idxmax(), "hour_label"]

    with st.container(key="sd-chart-day-windmap"):
        chart_header("מאיפה נושבת הרוח?", f"{spot_hebrew} · גררו את הסרגל לבחירת שעה · החץ מראה מאיפה הרוח מגיעה ולאן היא נושבת")
        hour = hour_slider(
            hours, default_hour,
            key=f"windmap_hour_{day_df['timestamp'].iloc[0][:10]}",
        )
        row = day_df.loc[day_df["hour_label"] == hour].iloc[0]
        wind_from = float(row["wind_direction"])
        rel_key, rel_label = wind_relative_to_shore(wind_from, spot["optimal_swell_direction"])

        st.markdown(
            flatten_html(f"""
            <div class="sd-wind-info">
                <div class="sd-wind-stat">
                    <span class="sd-wind-k">כיוון</span>
                    <span class="sd-wind-v">{compass_hebrew(wind_from)} · {wind_from:.0f}°</span>
                </div>
                <div class="sd-wind-stat">
                    <span class="sd-wind-k">מהירות</span>
                    <span class="sd-wind-v">{row['wind_speed']:.0f} קשר</span>
                </div>
                <div class="sd-wind-stat">
                    <span class="sd-wind-k">משבים</span>
                    <span class="sd-wind-v">{row['wind_gusts']:.0f} קשר</span>
                </div>
                <span class="sd-wind-badge sd-wind-{rel_key}">{rel_label}</span>
            </div>
            """),
            unsafe_allow_html=True,
        )
        # Persistent map; only the arrow angle changes -> smooth rotation.
        wind_map(
            spot["map_lat"], spot["map_lon"], wind_from, float(row["wind_speed"]),
            is_day=False,
            key="wind_map",
        )


# ---------------------------------------------------------------------------
# "Now" mini dashboard (overview, top of page)
#   One card that replaces the 7 separate metric cards: the current score
#   with a gauge, the sea conditions right now, and a 24-hour strip that
#   answers "when was / will be the best time to surf today?".
# ---------------------------------------------------------------------------
DAYLIGHT_HOURS = (5, 18)   # only these hours count as "best time to surf"
_TIER_NAME = {"elite": "אש", "good": "עובד", "meh": "בינוני", "flat": "שטוח", "na": "—"}
_TIER_RING = {"elite": "#DEFF9A", "good": "#b5e37a", "meh": "#7f9bd6", "flat": "#5d6d93", "na": "#5d6d93"}
_WIND_SHORT = {"onshore": "מהים", "offshore": "מהיבשה", "cross": "מהצד"}


def _hours_phrase(delta: int) -> str:
    if delta == 1:
        return "בעוד שעה"
    if delta == 2:
        return "בעוד שעתיים"
    return f"בעוד {delta} שעות"


def render_now_dashboard(forecast_df, now_row, spot_key: str) -> None:
    spot = HERZLIYA_SPOTS[spot_key]
    now_h = int(str(now_row["timestamp"])[11:13])
    score = float(now_row["predicted_score"])
    tier = score_tier(score)
    ring = _TIER_RING[tier]

    # --- gauge -------------------------------------------------------------
    circ = 2 * 3.14159 * 34
    dash = max(0.0, min(10.0, score)) / 10 * circ
    gauge = (
        f'<svg class="sd-now-gauge" viewBox="0 0 84 84" aria-hidden="true">'
        f'<circle cx="42" cy="42" r="34" class="sd-now-gauge-bg"/>'
        f'<circle cx="42" cy="42" r="34" class="sd-now-gauge-fg" style="stroke:{ring};'
        f'stroke-dasharray:{dash:.1f} {circ:.1f}"/></svg>'
        f'<div class="sd-now-score"><span>{score:.1f}</span><small>/10</small></div>'
    )

    # --- swell trend chip ---------------------------------------------------
    trend = float(now_row["swell_trend_3h"])
    if trend > 0.05:
        trend_html = f'<span class="sd-now-chip sd-up">▲ הים עולה {abs(trend):.2f} מ\' ב-3 שעות</span>'
    elif trend < -0.05:
        trend_html = f'<span class="sd-now-chip sd-down">▼ הים יורד {abs(trend):.2f} מ\' ב-3 שעות</span>'
    else:
        trend_html = '<span class="sd-now-chip">● הים יציב</span>'

    # --- conditions right now -----------------------------------------------
    rel_key, _ = wind_relative_to_shore(float(now_row["wind_direction"]), spot["optimal_swell_direction"])
    tide = now_row["tide"]
    tide_txt = "—" if tide != tide else f'<bdi dir="ltr">{float(tide):+.2f}</bdi> מ\''   # NaN-safe
    stats = [
        ("fa-solid fa-water", "גל", f"{now_row['wave_height']:.1f} מ'", f"מחזור {now_row['wave_period']:.0f} שנ'"),
        ("fa-solid fa-compass", "כיוון גל", compass_hebrew(now_row["wave_direction"]), f"{now_row['degrees_off_optimal']:.0f}° מהאידיאלי"),
        ("fa-solid fa-wind", "רוח", f"{now_row['wind_speed']:.0f} קשר", _WIND_SHORT[rel_key]),
        ("fa-solid fa-gauge-high", "משבים", f"{now_row['wind_gusts']:.0f} קשר", ""),
        ("fa-solid fa-arrows-up-down", "גאות", tide_txt, ""),
        ("fa-solid fa-bolt", "אנרגיה", f"{now_row['wave_energy']:.0f}", "H²×T"),
    ]
    stats_html = "".join(
        f'<div class="sd-now-stat"><div class="sd-now-k"><i class="{icon}"></i>{k}</div>'
        f'<div class="sd-now-v">{v}</div>' + (f'<div class="sd-now-s">{sub}</div>' if sub else "") + "</div>"
        for icon, k, v, sub in stats
    )

    # --- today: best time + 24h strip ---------------------------------------
    day = forecast_df[forecast_df["timestamp"].str.startswith(_today().isoformat())].copy()
    day["h"] = day["timestamp"].str[11:13].astype(int)
    light = day[(day["h"] >= DAYLIGHT_HOURS[0]) & (day["h"] <= DAYLIGHT_HOURS[1])]
    best = light.loc[light["predicted_score"].idxmax()] if not light.empty else None
    left = light[light["h"] >= now_h]
    best_left = left.loc[left["predicted_score"].idxmax()] if not left.empty else None

    if best is None:
        verdict = "אין עדיין תחזית להיום."
    elif int(best["h"]) == now_h:
        verdict = (f'<b>עכשיו זה הזמן!</b> זו השעה הכי טובה היום '
                   f'<span class="sd-now-pill">{best["predicted_score"]:.1f}</span>')
    elif int(best["h"]) > now_h:
        verdict = (f'השעה הכי טובה היום: <b>{int(best["h"]):02d}:00</b> '
                   f'<span class="sd-now-pill">{best["predicted_score"]:.1f}</span> · {_hours_phrase(int(best["h"]) - now_h)}')
    else:
        verdict = (f'השעה הכי טובה היום הייתה <b>{int(best["h"]):02d}:00</b> '
                   f'<span class="sd-now-pill">{best["predicted_score"]:.1f}</span>')
        if best_left is not None and int(best_left["h"]) != now_h:
            verdict += (f'<br>מה שנשאר: <b>{int(best_left["h"]):02d}:00</b> '
                        f'<span class="sd-now-pill">{best_left["predicted_score"]:.1f}</span>')
        elif best_left is not None:
            verdict += f'<br>מה שנשאר היום — עכשיו זה הכי טוב <span class="sd-now-pill">{score:.1f}</span>'
        else:
            verdict += "<br>האור נגמר להיום — שווה להציץ במחר במטריצה למטה."

    best_h = int(best["h"]) if best is not None else -1
    bars = ""
    for _, r in day.iterrows():
        h, sc = int(r["h"]), float(r["predicted_score"])
        cls = ["sd-now-bar"]
        if not (DAYLIGHT_HOURS[0] <= h <= DAYLIGHT_HOURS[1]):
            cls.append("sd-night")
        if h < now_h:
            cls.append("sd-past")
        if h == now_h:
            cls.append("sd-is-now")
        if h == best_h:
            cls.append("sd-is-best")
        height = max(8.0, min(100.0, sc * 10))
        bars += (f'<div class="{" ".join(cls)}" title="{h:02d}:00 · {sc:.1f}">'
                 f'<span style="height:{height:.0f}%;background:{_TIER_RING[score_tier(sc)]}"></span></div>')
    ticks = "".join(f'<span style="left:{h / 23 * 100:.2f}%">{h:02d}</span>' for h in (0, 6, 12, 18, 23))

    st.markdown(
        flatten_html(f"""
        <div class="sd-now">
            <div class="sd-now-top">
                <div class="sd-now-gauge-wrap">{gauge}</div>
                <div class="sd-now-head">
                    <div class="sd-now-title">מצב הים עכשיו · {now_h:02d}:00</div>
                    <div class="sd-now-tier" style="color:{ring}">{_TIER_NAME[tier]}</div>
                    <div class="sd-now-chips">{trend_html}</div>
                </div>
            </div>
            <div class="sd-now-grid">{stats_html}</div>
            <div class="sd-now-today">
                <div class="sd-now-verdict"><i class="fa-solid fa-trophy"></i><div>{verdict}</div></div>
                <div class="sd-now-strip" dir="ltr">{bars}</div>
                <div class="sd-now-ticks" dir="ltr">{ticks}</div>
                <div class="sd-now-legend">כל עמודה = שעה היום · גובה = ציון חזוי · מסומנות: עכשיו ★ הכי טוב · שעות חושך מעומעמות</div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )


MATRIX_HOURS = ["06:00", "08:00", "10:00", "14:00", "18:00"]
MATRIX_DAYS = 7
HEB_WEEKDAYS = ["שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת", "ראשון"]


# ---------------------------------------------------------------------------
# Drill-down view state
#   selected_day == 0        -> Overview (the 7-day glass matrix)
#   selected_day in 1..DAYS  -> Detail view for (today + selected_day - 1)
#
# The 7-day matrix is rendered by a small inline custom component (below):
# clicking a day header sends the day number back to Python as a trigger,
# so the view switches with a normal fast rerun -- no full page reload, and
# session state (selected spot) is kept.
#
# The headers are still real "?day=<n>" links, so Ctrl/middle-click "open in
# new tab" keeps working; that path is handled by the query-param code here.
# ---------------------------------------------------------------------------
if "selected_day" not in st.session_state:
    st.session_state.selected_day = 0

_day_param = st.query_params.get("day")
if _day_param is not None:
    try:
        st.session_state.selected_day = max(0, min(MATRIX_DAYS, int(_day_param)))
    except (TypeError, ValueError):
        pass
    del st.query_params["day"]


# Inline CCv2 component: renders the matrix HTML and reports day-header
# clicks. isolate_styles=False -> the table uses the app's global CSS
# (sd-matrix / sd-day-link classes) exactly as before.
_FORECAST_MATRIX = st.components.v2.component(
    "surf_forecast_matrix",
    html="""
<div class="sd-matrix-host"></div>
""",
    js="""
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const host = parentElement.querySelector(".sd-matrix-host")
  if (!host) return

  // Only touch the DOM when the matrix actually changed (avoids re-running
  // the entrance animation on unrelated reruns).
  const html = (data && data.html) || ""
  if (host._sdHtml !== html) {
    host.innerHTML = html
    host._sdHtml = html
  }

  const onClick = (e) => {
    const link = e.target.closest("a.sd-day-link")
    if (!link || !host.contains(link)) return
    // Let Ctrl/Cmd/Shift/middle-click open the ?day= link in a new tab.
    if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    const main = document.querySelector('[data-testid="stMain"]')
    if (main) main.scrollTo({ top: 0 })
    window.scrollTo({ top: 0 })
    setTriggerValue("day", Number(link.dataset.day))
  }
  host.addEventListener("click", onClick)
  return () => host.removeEventListener("click", onClick)
}
""",
    isolate_styles=False,
)


# Invisible helper for clean overview <-> day-view switches. Streamlit swaps
# elements one by one, so for ~0.5s the OLD view's leftovers (e.g. the matrix)
# would still show under the NEW view's first elements. On those clicks this
# adds `sd-switching` to <body>; CSS (styles.py) then hides stale elements
# below the toolbar until the rerun finishes. Prev/Next keep the default
# in-place update, since both days share the same layout.
_VIEW_SWITCH = st.components.v2.component(
    "surf_view_switch",
    html="<span></span>",
    js="""
export default function () {
  if (window.__sdViewSwitch) return
  window.__sdViewSwitch = true
  const body = document.body
  let observer = null, poll = null, timer = null
  const end = () => {
    body.classList.remove("sd-switching")
    if (observer) observer.disconnect()
    clearInterval(poll)
    clearTimeout(timer)
  }
  // Done = the target view's anchor element is rendered fresh by the new run
  // and no stale leftovers remain anywhere.
  const isFresh = (sel, notText) => {
    const el = document.querySelector(sel)
    if (!el || el.closest('[data-stale="true"]')) return false
    return notText === undefined || el.textContent.trim() !== notText
  }
  const start = (sel, notText) => {
    end()
    body.classList.add("sd-switching")
    timer = setTimeout(end, 6000)  // safety net
    const check = () => {
      if (isFresh(sel, notText) && !document.querySelector('[data-stale="true"]')) end()
    }
    // Skip the first frames: the rerun hasn't started marking elements stale yet.
    setTimeout(() => {
      observer = new MutationObserver(check)
      observer.observe(body, { subtree: true, childList: true, attributes: true, attributeFilter: ["data-stale"] })
      poll = setInterval(check, 100)
    }, 120)
  }
  document.addEventListener("click", (e) => {
    if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return
    const title = document.querySelector(".sd-detail-title")
    if (e.target.closest("a.sd-day-link")) start(".sd-detail-title")
    else if (e.target.closest(".st-key-nav_back button")) start(".sd-matrix-wrap")
    else if (e.target.closest(".st-key-nav_prev button:not(:disabled), .st-key-nav_next button:not(:disabled)"))
      start(".sd-detail-title", title ? title.textContent.trim() : undefined)
  }, true)
}
""",
    isolate_styles=False,
)



def _go_to_day(day: int) -> None:
    """Nav-button callback: 0 = overview, 1..MATRIX_DAYS = that day's detail view."""
    st.session_state.selected_day = max(0, min(MATRIX_DAYS, int(day)))


def _on_matrix_day_click() -> None:
    """Runs before the script body, so the detail view renders in this same rerun."""
    day = st.session_state["forecast_matrix"].day
    if day:
        st.session_state.selected_day = max(1, min(MATRIX_DAYS, int(day)))


# ---------------------------------------------------------------------------
# Spot picker map (dialog)
#   Instead of a dropdown, the forecast spot is chosen by clicking a point on
#   a map of the Herzliya spots. The chosen spot lives in
#   st.session_state.predict_spot (English key).
# ---------------------------------------------------------------------------
if st.session_state.get("predict_spot") not in HERZLIYA_SPOTS:
    st.session_state.predict_spot = SPOT_KEYS[0]


@st.dialog("בחירת חוף במפה", width="large")
def spot_picker_dialog() -> None:
    import pydeck as pdk

    current = st.session_state.predict_spot
    points = [
        {
            "key": k,
            "name": v["hebrew"],
            "lat": v["map_lat"],
            "lon": v["map_lon"],
            # Highlight the currently selected spot in neon lime.
            "color": [222, 255, 154, 240] if k == current else [22, 78, 160, 235],
        }
        for k, v in HERZLIYA_SPOTS.items()
    ]
    center_lat = sum(p["lat"] for p in points) / len(points)
    center_lon = sum(p["lon"] for p in points) / len(points)

    deck = pdk.Deck(
        layers=[
            pdk.Layer(
                "ScatterplotLayer",
                id="spots",
                data=points,
                get_position="[lon, lat]",
                get_fill_color="color",
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=2,
                stroked=True,
                get_radius=60,
                radius_min_pixels=10,
                radius_max_pixels=22,
                pickable=True,
                auto_highlight=True,
            ),
        ],
        initial_view_state=pdk.ViewState(
            latitude=center_lat, longitude=center_lon, zoom=13.3, pitch=0
        ),
        map_style="dark",
        tooltip={"text": "{name}\nלחצו לבחירה"},
    )

    st.caption("לחצו על נקודה במפה כדי לבחור את החוף לחיזוי.")
    event = st.pydeck_chart(
        deck,
        on_select="rerun",
        selection_mode="single-object",
        key="spot_map",
        height=460,
    )

    selected = (event.selection or {}).get("objects", {}).get("spots") or []
    if selected:
        st.session_state.predict_spot = selected[0]["key"]
        st.rerun()


# ---------------------------------------------------------------------------
# Theme: single ocean-blue / neon-lime palette
# ---------------------------------------------------------------------------
theme = get_theme()

st.markdown(build_css(theme), unsafe_allow_html=True)
_VIEW_SWITCH(key="sd_view_switch")


# ---------------------------------------------------------------------------
# Sidebar: session logging
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sd-eyebrow">מודול קלט</div>', unsafe_allow_html=True)
    st.markdown("### תיעוד גלישה")
    st.caption(
        "כל גלישה שמתועדת כאן מושכת אוטומטית את נתוני הים, הרוח, הגאות ומגמת "
        "הגל האמיתיים מ-Open-Meteo, ומצטרפת לנתוני האימון של המודל שלך."
    )

    # Inside a form, changing the spot/date/hour/score does NOT rerun the
    # whole dashboard -- only pressing "save" does.
    with st.form("log_session_form", border=False):
        log_spot_hebrew = st.selectbox(
            "חוף",
            options=[HERZLIYA_SPOTS[k]["hebrew"] for k in SPOT_KEYS],
            key="log_spot",
        )
        session_date = st.date_input("תאריך", value=_today(), max_value=_today())
        session_hour = st.time_input("שעה", value=dt_time(hour=8, minute=0))
        # Pills instead of st.slider: easier to tap on a phone, and Streamlit's
        # slider thumb is mirrored on Hebrew-language browsers.
        my_score_input = st.pills(
            "הציון שלי (1-10)", options=list(range(1, 11)), default=7,
            selection_mode="single", key="log_score",
        )

        log_clicked = st.form_submit_button("💾 שמור גלישה", type="primary", width="stretch")

    log_spot_key = SPOT_HEBREW_TO_ENGLISH[log_spot_hebrew]
    log_spot = HERZLIYA_SPOTS[log_spot_key]

    if log_clicked and my_score_input is None:
        st.error("בחרו ציון בין 1 ל-10 לפני השמירה.")
    elif log_clicked:
        date_str = session_date.strftime("%Y-%m-%d")
        hour_str = f"{session_hour.hour:02d}:00"

        with st.spinner("שולף נתוני ים, רוח ומגמת גל מ-Open-Meteo..."):
            marine, wind = fetch_session_conditions(log_spot["lat"], log_spot["lon"], date_str, hour_str)

        if marine is None or wind is None:
            st.error(
                "לא הצלחנו לשלוף נתונים היסטוריים לתאריך/שעה שנבחרו. "
                "ייתכן שהתאריך רחוק מדי בעבר או שיש בעיית חיבור."
            )
        else:
            degrees_off = float(
                compute_degrees_off_optimal(marine["wave_direction"], log_spot["optimal_swell_direction"])
            )
            wave_energy = float(compute_wave_energy(marine["wave_height"], marine["wave_period"]))
            swell_trend_3h = float(marine["wave_height"] - marine["wave_height_t_minus_3"])
            mixed_swell_penalty = float(
                compute_mixed_swell_penalty(marine["wind_wave_height"], marine["wave_height"])
            )
            target_dt = datetime.strptime(f"{date_str} {hour_str}", "%Y-%m-%d %H:%M")
            hour_of_day = target_dt.hour
            is_weekend = int(target_dt.weekday() in ISRAELI_WEEKEND_WEEKDAYS)

            new_row = {
                "date": date_str,
                "hour": hour_str,
                "beach_name": log_spot_key,
                "wave_height": marine["wave_height"],
                "wave_period": marine["wave_period"],
                "wave_direction": marine["wave_direction"],
                "wind_speed": wind["wind_speed"],
                "wind_direction": wind["wind_direction"],
                "wind_gusts": wind["wind_gusts"],
                "tide": marine["tide"],
                "wave_energy": round(wave_energy, 2),
                "swell_trend_3h": round(swell_trend_3h, 3),
                "mixed_swell_penalty": round(mixed_swell_penalty, 3),
                "degrees_off_optimal": round(degrees_off, 1),
                "hour_of_day": hour_of_day,
                "is_weekend": is_weekend,
                "my_score": my_score_input,
            }
            append_session(new_row)
            st.success(f"נשמר: {log_spot_hebrew} · {date_str} · {hour_str} 🤙")

    st.markdown('<div class="sd-divider"></div>', unsafe_allow_html=True)

    sessions_df = load_sessions()
    existing_sessions = sessions_df
    st.caption(storage_description())
    st.metric("סה\"כ גלישות מתועדות", len(existing_sessions))
    if len(existing_sessions) > 0:
        with st.expander("צפה בכל הגלישות"):
            st.dataframe(existing_sessions, width="stretch", height=220)

    st.markdown('<div class="sd-divider"></div>', unsafe_allow_html=True)

    # -----------------------------------------------------------------
    # LLM report generation settings
    # -----------------------------------------------------------------
    st.markdown('<div class="sd-eyebrow">מודול AI</div>', unsafe_allow_html=True)
    st.markdown("### דוח מצב ים ב-Claude")
    st.caption(
        "דוח מצב הים נכתב על ידי Claude, באמצעות מפתח API שמוגדר בצד השרת "
        "(Streamlit secrets) — לא נדרש להזין מפתח כאן."
    )

    try:
        anthropic_api_key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        # Raised if no secrets.toml exists at all (local dev without one set up yet).
        anthropic_api_key = None
    if not anthropic_api_key:
        st.warning(
            "לא נמצא מפתח `ANTHROPIC_API_KEY` ב-Streamlit secrets. "
            "הוסיפו אותו לקובץ `.streamlit/secrets.toml` (מקומית) או "
            "בהגדרות ה-Secrets של האפליקציה (בענן) כדי להפעיל את יצירת הדוח.",
            icon="🔑",
        )

    llm_model_label = st.selectbox(
        "מודל",
        options=list(LLM_MODEL_OPTIONS.keys()),
        key="llm_model_label",
    )
    if not ANTHROPIC_SDK_AVAILABLE:
        st.warning(
            "חבילת `anthropic` לא מותקנת. הריצו `pip install anthropic` "
            "כדי להפעיל את יצירת הדוח.",
            icon="⚠️",
        )


# ---------------------------------------------------------------------------
# Main page: prediction-first dashboard
# ---------------------------------------------------------------------------
st.markdown(
    flatten_html("""
    <div class="sd-hero">
        <div class="sd-hero-info">
            <div class="sd-hero-eyebrow">הרצליה · חיזוי גלישה אישי</div>
            <div class="sd-hero-sub">תחזית שמבוססת על הגלישות שלך ועל נתוני ים ורוח חיים מ-Open-Meteo.</div>
        </div>
        <div class="sd-hero-brand">
            <div class="sd-hero-mark"><i class="fa-solid fa-water"></i></div>
            <div class="sd-hero-wordmark">
                <div class="sd-hero-title">Score</div>
                <div class="sd-hero-tagline">Surf<span>Check</span></div>
            </div>
        </div>
    </div>
    """),
    unsafe_allow_html=True,
)
st.markdown('<div class="sd-divider"></div>', unsafe_allow_html=True)

if len(sessions_df) <= MIN_ROWS_TO_TRAIN:
    st.markdown(
        flatten_html(f"""
        <div class="sd-empty">
            <b>אין עדיין מספיק נתונים לאימון המודל.</b><br/>
            תעדו לפחות {MIN_ROWS_TO_TRAIN + 1} גלישות דרך הסרגל הצדדי — כרגע יש {len(sessions_df)}.
        </div>
        """),
        unsafe_allow_html=True,
    )
else:
    surf_model, trained_feature_columns, validation_mae, feature_importances = train_model(sessions_df)

    top_col1, top_col2 = st.columns([2, 1], vertical_alignment="bottom")
    with top_col1:
        predict_spot_key = st.session_state.predict_spot
        predict_spot = HERZLIYA_SPOTS[predict_spot_key]
        predict_spot_hebrew = predict_spot["hebrew"]
        st.markdown('<p class="sd-field-label">חוף לחיזוי</p>', unsafe_allow_html=True)
        if st.button(
            predict_spot_hebrew,
            key="open_spot_map",
            icon=":material/map:",
            width="stretch",
        ):
            spot_picker_dialog()
    with top_col2:
        refresh_clicked = st.button(
            "רענן תחזית", key="refresh_forecast", icon=":material/refresh:", width="stretch"
        )

    # The forecast button forces fresh data from Open-Meteo (otherwise the
    # forecast is cached for 30 minutes).
    if refresh_clicked:
        fetch_upcoming_forecast.clear()
        build_scored_forecast.clear()

    with st.spinner("שולף תחזית 7 ימים מ-Open-Meteo..."):
        fetch_error = ""
        try:
            forecast_df = build_scored_forecast(predict_spot_key, sessions_df, MATRIX_DAYS)
        except requests.RequestException as exc:
            forecast_df = None
            fetch_error = describe_fetch_error(exc)

    if forecast_df is None or forecast_df.empty:
        st.error(
            "לא הצלחנו לשלוף תחזית מ-Open-Meteo כרגע. "
            + (fetch_error + " " if fetch_error else "")
            + "נסו שוב בעוד רגע עם הכפתור 'רענן תחזית'."
        )
    else:
        # The forecast starts at 00:00 today -> pick the row for the current
        # hour (timestamps are "YYYY-MM-DDTHH:00" strings, so they sort as text).
        current_hour_ts = _now().strftime("%Y-%m-%dT%H:00")
        past_or_now = forecast_df[forecast_df["timestamp"] <= current_hour_ts]
        now_row = past_or_now.iloc[-1] if not past_or_now.empty else forecast_df.iloc[0]

        # =====================================================================
        # DETAIL VIEW  --  drill-down into a single day (selected_day > 0)
        # Rendered instead of the overview; st.stop() halts the run before the
        # overview section below, so the overview stays byte-for-byte as-is.
        # =====================================================================
        if st.session_state.selected_day > 0:
            sel = max(1, min(MATRIX_DAYS, int(st.session_state.selected_day)))
            detail_day = _today() + timedelta(days=sel - 1)
            weekday_label = HEB_WEEKDAYS[detail_day.weekday()]

            # --- Navigation: Back / Prev / Next ---------------------------------
            # on_click callbacks update the view state BEFORE the rerun, so the
            # target view renders in that same run (no extra st.rerun() pass
            # that briefly re-draws the old day first).
            nav_back, nav_prev, nav_next = st.columns([2, 1, 1])
            with nav_back:
                st.button(
                    "חזרה לסקירה", key="nav_back", icon=":material/grid_view:", width="stretch",
                    on_click=_go_to_day, args=(0,),
                )
            with nav_prev:
                # RTL: "earlier" points right; the icon sits on the right edge.
                st.button(
                    "היום הקודם", key="nav_prev", icon=":material/chevron_right:",
                    width="stretch", disabled=(sel <= 1),
                    on_click=_go_to_day, args=(sel - 1,),
                )
            with nav_next:
                # "later" points left; icon_position="right" puts it last in the
                # DOM, which RTL renders on the left edge.
                st.button(
                    "היום הבא", key="nav_next", icon=":material/chevron_left:", icon_position="right",
                    width="stretch", disabled=(sel >= MATRIX_DAYS),
                    on_click=_go_to_day, args=(sel + 1,),
                )

            # --- Title ---------------------------------------------------------
            st.markdown(
                f'<div class="sd-detail-title">{weekday_label} · {detail_day.strftime("%d/%m")}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="sd-detail-sub">פירוט שעתי · {predict_spot_hebrew} · '
                f'יום {sel} מתוך {MATRIX_DAYS}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="sd-divider"></div>', unsafe_allow_html=True)

            # --- Slice the forecast down to this calendar day ------------------
            day_iso = detail_day.isoformat()
            day_df = forecast_df[
                forecast_df["timestamp"].astype(str).str.startswith(day_iso)
            ].copy()

            if day_df.empty:
                st.markdown(
                    flatten_html("""
                    <div class="sd-empty">
                        <b>אין נתוני תחזית ליום זה.</b><br/>
                        ייתכן שהיום נמצא מחוץ לטווח התחזית של Open-Meteo.
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
                st.stop()

            day_df = day_df.sort_values("timestamp")
            day_df["hour_label"] = (
                day_df["timestamp"].astype(str).str.split("T").str[1].str.slice(0, 5)
            )

            # --- Day summary metric cards --------------------------------------
            peak_score = float(day_df["predicted_score"].max())
            best_hour = day_df.loc[day_df["predicted_score"].idxmax(), "hour_label"]
            max_wave = float(day_df["wave_height"].max())
            avg_wind = float(day_df["wind_speed"].mean())

            d1, d2, d3 = st.columns(3)
            with d1:
                render_metric_card("fa-solid fa-trophy", f"ציון שיא · {best_hour}", f"{peak_score:.1f} / 10")
            with d2:
                render_metric_card("fa-solid fa-water", "גובה גל מרבי", f"{max_wave:.1f} מ'")
            with d3:
                render_metric_card("fa-solid fa-wind", "רוח ממוצעת", f"{avg_wind:.0f} קשר")

            st.write("")

            # --- Hourly trends (modern stacked panels, see charts.py) ----------
            with st.container(key="sd-chart-day-score"):
                chart_header("ציון חזוי וגובה גל — שעה אחר שעה", "העבירו את העכבר על הגרף לקריאת כל הערכים בשעה נתונה")
                st.plotly_chart(
                    score_and_wave_figure(
                        day_df["hour_label"], day_df["predicted_score"], day_df["wave_height"], theme
                    ),
                    width="stretch", config=PLOTLY_CONFIG,
                )

            with st.container(key="sd-chart-day-wind"):
                chart_header("רוח ומשבים — שעה אחר שעה", "קו: מהירות רוח · עמודות: משבים (קשר)")
                st.plotly_chart(
                    wind_figure(day_df["hour_label"], day_df["wind_speed"], day_df["wind_gusts"], theme),
                    width="stretch", config=PLOTLY_CONFIG,
                )

            render_wind_map(
                day_df, predict_spot_key, predict_spot_hebrew, theme,
                is_today=(detail_day == _today()),
            )

            # --- Full hourly data table ----------------------------------------
            with st.expander("טבלת נתונים שעתית מלאה"):
                st.dataframe(
                    day_df[
                        [
                            "hour_label", "predicted_score", "wave_height", "wave_period",
                            "wave_energy", "degrees_off_optimal", "wind_speed", "wind_gusts", "tide",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

            st.stop()

        # --- Mini dashboard: the sea right now + best time today ---------------
        render_now_dashboard(forecast_df, now_row, predict_spot_key)

        st.write("")

        # --- Hero: 7-day forecast matrix --------------------------------------
        st.markdown("#### מטריצת חיזוי שבועית")
        st.caption("כל תא: ציון חזוי / גובה גל. הצבע מקודד את איכות הגלישה הצפויה.")

        forecast_lookup = forecast_df.set_index("timestamp")
        today = _today()

        header_cells = ""
        for d in range(MATRIX_DAYS):
            day = today + timedelta(days=d)
            weekday_label = HEB_WEEKDAYS[day.weekday()]
            # Clickable drill-down link. A plain click is intercepted by the
            # matrix component (no page reload); href is the new-tab fallback.
            header_cells += (
                f'<th><a class="sd-day-link{" sd-day-today" if d == 0 else ""}" '
                f'href="?day={d + 1}" data-day="{d + 1}" target="_self" '
                f'title="פירוט שעתי ליום זה">{weekday_label}<br/>{day.strftime("%d/%m")}</a></th>'
            )

        rows_html = ""
        for hour in MATRIX_HOURS:
            row_cells = f'<th class="sd-hourcol">{hour}</th>'
            for d in range(MATRIX_DAYS):
                day = today + timedelta(days=d)
                ts = f"{day.isoformat()}T{hour}"
                if ts in forecast_lookup.index:
                    cell = forecast_lookup.loc[ts]
                    score = float(cell["predicted_score"])
                    height = float(cell["wave_height"])
                    tier = score_tier(score)
                    style = TIER_STYLES[tier]
                    row_cells += (
                        f'<td style="background:{style["bg"]};color:{style["text"]};'
                        f'box-shadow:{style["glow"]};">'
                        f'<span class="sd-score">{score:.1f}</span>'
                        f'<span class="sd-height">{height:.1f}m</span></td>'
                    )
                else:
                    style = TIER_STYLES["na"]
                    row_cells += (
                        f'<td style="background:{style["bg"]};color:{style["text"]};">'
                        f'<span class="sd-score">—</span></td>'
                    )
            rows_html += f"<tr>{row_cells}</tr>"

        matrix_html = flatten_html(f"""
        <div class="sd-matrix-wrap">
            <table class="sd-matrix">
                <thead><tr><th></th>{header_cells}</tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
            <div class="sd-legend">
                <div><span class="sd-swatch" style="background:{TIER_STYLES['elite']['bg']}"></span>8.0–10 · אש</div>
                <div><span class="sd-swatch" style="background:{TIER_STYLES['good']['bg']}"></span>6.5–8.0 · עובד</div>
                <div><span class="sd-swatch" style="background:{TIER_STYLES['meh']['bg']}"></span>4.0–6.5 · בינוני</div>
                <div><span class="sd-swatch" style="background:{TIER_STYLES['flat']['bg']}"></span>מתחת ל-4 · שטוח</div>
            </div>
        </div>
        """)
        _FORECAST_MATRIX(
            data={"html": matrix_html},
            key="forecast_matrix",
            on_day_change=_on_matrix_day_click,
        )

        st.write("")

        # --- 7-day trend chart: predicted score + wave height -----------------
        with st.container(key="sd-chart-week"):
            chart_header("מגמת ציון וגובה גל — 7 ימים", "תחזית שעתית לשבוע הקרוב · האזור המודגש = ציון 6.5 ומעלה")
            st.plotly_chart(
                score_and_wave_figure(
                    forecast_df["timestamp"], forecast_df["predicted_score"], forecast_df["wave_height"],
                    theme, multi_day=True,
                ),
                width="stretch", config=PLOTLY_CONFIG,
            )

        # --- Model internals ----------------------------------------------------
        with st.expander("פרטים טכניים על המודל"):
            if validation_mae is not None:
                st.write(f"**שגיאה ממוצעת בבדיקה (MAE):** {validation_mae:.2f} מתוך סקאלה של 1-10")
                st.caption(
                    "נמדד ב-Cross-Validation חוזר: כל גלישה נחזתה על ידי מודל שלא ראה אותה, "
                    "5 פעמים בחלוקות שונות, והשגיאות מוצעו. המודל עצמו מאומן על כל הגלישות."
                )
            else:
                st.write("**עדיין אין מספיק נתונים לבדיקת דיוק אמינה** - המודל אומן על כלל הנתונים הקיימים.")
            st.write("**חשיבות משתנים (Feature Importances):**")
            st.dataframe(feature_importances.rename("חשיבות").round(3), width="stretch")

        # --- Live LLM surf report ------------------------------------------
        st.markdown("#### דוח מצב ים חי")
        st.caption("Claude יכתוב דוח קליל וקצר על מצב הים כרגע, על בסיס כל הנתונים שחושבו למעלה.")

        generate_report_clicked = st.button(
            "נסח לי דוח מצב לים", key="generate_report", icon=":material/auto_awesome:",
            type="primary", width="stretch",
        )

        if generate_report_clicked:
            if not anthropic_api_key:
                st.warning(
                    "לא נמצא מפתח `ANTHROPIC_API_KEY` מוגדר ב-Streamlit secrets. "
                    "פנו למנהל האפליקציה כדי להגדיר אותו לפני יצירת הדוח.",
                    icon="🔑",
                )
            elif not ANTHROPIC_SDK_AVAILABLE:
                st.error(
                    "חבילת `anthropic` לא מותקנת בסביבה הזו. הריצו "
                    "`pip install anthropic` והפעילו מחדש את האפליקציה."
                )
            else:
                # Build the prompt only when it's actually needed.
                tone = "stoked but chill, uses light surf slang, no cheesy puns"
                prompt_row = now_row.to_dict()
                prompt_row["beach_name"] = predict_spot_key
                result = predict_and_build_prompt(
                    surf_model, trained_feature_columns, prompt_row, predict_spot_hebrew, tone
                )
                model_id = LLM_MODEL_OPTIONS[llm_model_label]
                try:
                    with st.spinner("Claude כותב את הדוח..."):
                        report_text = call_claude_for_surf_report(
                            result["llm_prompt"], anthropic_api_key, model_id
                        )
                    st.markdown(
                        flatten_html(f"""
                        <div class="sd-report-card">
                            <span class="sd-report-emoji">🤙</span>{report_text}
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )
                except anthropic.AuthenticationError:
                    st.error("🔑 מפתח ה-API שהוזן לא תקין. בדקו אותו בקונסולת Anthropic ונסו שוב.")
                except anthropic.RateLimitError:
                    st.error("⏳ הגעתם למגבלת קצב הבקשות של Anthropic. נסו שוב בעוד רגע.")
                except anthropic.APIConnectionError:
                    st.error("📡 לא הצלחנו להתחבר ל-API של Anthropic. בדקו את חיבור האינטרנט ונסו שוב.")
                except anthropic.APIError as e:
                    st.error(f"⚠️ שגיאה מצד ה-API של Anthropic: {e}")
                except Exception as e:
                    st.error(f"⚠️ קרתה תקלה לא צפויה בזמן יצירת הדוח: {e}")

        with st.expander("צפה בכל שעות התחזית"):
            st.dataframe(
                forecast_df[
                    [
                        "timestamp",
                        "wave_height",
                        "wave_period",
                        "wave_direction",
                        "wave_energy",
                        "swell_trend_3h",
                        "mixed_swell_penalty",
                        "degrees_off_optimal",
                        "wind_speed",
                        "wind_direction",
                        "wind_gusts",
                        "tide",
                        "hour_of_day",
                        "is_weekend",
                        "predicted_score",
                    ]
                ],
                width="stretch",
            )