"""
styles.py
=========
All CSS / visual-theme definitions for the Herzliya surf dashboard:

- `TIER_STYLES` / `score_tier`: color mapping used by the 7-day forecast
  matrix cells.
- `get_theme`: returns the app's single ocean-blue / neon-lime color/shadow
  palette as a dict.
- `build_css`: renders that palette into the full CSS block (Syne / Outfit /
  JetBrains Mono fonts, FontAwesome CDN, glassmorphism cards, ocean-gradient
  background, entrance animations, mobile-first responsive rules, hover
  transitions, etc.) as a single string ready to hand to
  `st.markdown(..., unsafe_allow_html=True)`.
- `render_metric_card`: the icon-injection point for FontAwesome/Lucide
  icons in the dashboard's metric row.

Design language: "ocean-inspired" premium dashboard. Ocean-blue
backdrop (#0d1633) with layered ocean-hued radial gradients, dark-slate
*glassmorphism* panels (semi-transparent + backdrop-filter: blur(20px)) hair-
lined with a 1px Neon Lime (#DEFF9A) border-glow, so the lime accent pops as
the single source of energy on the page. Fonts: 'Syne' for editorial headings,
'Outfit' for body.
"""

import functools

import numpy as np
import streamlit as st


def flatten_html(html: str) -> str:
    """
    Collapse a multi-line HTML/CSS string into a single line.

    Streamlit's st.markdown(..., unsafe_allow_html=True) only reliably
    treats the FIRST line of a multi-line string as raw HTML -- every line
    after that gets its tags escaped and shown as literal visible text
    (see https://github.com/streamlit/streamlit/issues/859). Since CSS and
    HTML are both whitespace-insensitive between tokens/rules, joining
    every line with a single space sidesteps the bug entirely.
    """
    return " ".join(line.strip() for line in html.strip().splitlines() if line.strip())


# Matrix tier colors for the 7-day heat-map. Tuned to sit on the ocean-blue
# backdrop, with Neon Lime reserved for the top tier.
TIER_STYLES = {
    "elite": {"bg": "#DEFF9A", "text": "#08210c", "glow": "0 0 0 rgba(0,0,0,0)"},
    "good": {"bg": "#3f5a24", "text": "#DEFF9A", "glow": "0 0 0 rgba(0,0,0,0)"},
    "meh": {"bg": "#26376a", "text": "#b0c0dc", "glow": "0 0 0 rgba(0,0,0,0)"},
    "flat": {"bg": "#1d2b58", "text": "#7f8fb2", "glow": "0 0 0 rgba(0,0,0,0)"},
    "na": {"bg": "#18244b", "text": "#5d6d93", "glow": "0 0 0 rgba(0,0,0,0)"},
}


def score_tier(score) -> str:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return "na"
    if score >= 8:
        return "elite"
    if score >= 6.5:
        return "good"
    if score >= 4:
        return "meh"
    return "flat"


def get_theme() -> dict:
    """
    Return the app's single color/shadow palette (ocean blue + neon lime),
    as a dict keyed exactly like the variables used throughout the CSS block:

        BG, APP_BG, PANEL, PANEL_RGBA, BORDER, BORDER_STRONG, ACCENT,
        ACCENT_DIM, ACCENT_ON, TEXT, TEXT_MUTED, SHADOW_SOFT, SHADOW_CARD,
        SHADOW_CARD_HOVER, GLOW, HERO_GLOW, MATRIX_HEAD, DANGER, DANGER_BG,
        DANGER_BORDER.

    Two keys carry the "ocean" identity:
      - PANEL   : an *opaque* slate used where a solid color is required
                  (e.g. Plotly's paper_bgcolor in charts.py).
      - PANEL_RGBA / APP_BG : the semi-transparent glass fill and the layered
                  radial-gradient backdrop that make the ocean aesthetic.
    """
    return {
        "BG": "#0d1633",
        # Layered ocean depth: a lime glow bleeding from the top-left, a cool
        # teal current top-right, and a deep-sea blue rising from the bottom.
        "APP_BG": (
            "radial-gradient(1200px 720px at 12% -15%, rgba(222,255,154,0.10), transparent 55%),"
            "radial-gradient(1000px 620px at 88% -5%, rgba(46,124,186,0.28), transparent 52%),"
            "radial-gradient(1100px 820px at 50% 118%, rgba(22,64,112,0.45), transparent 60%),"
            "#0d1633"
        ),
        "PANEL": "#1c2b57",             # opaque slate (solid-color fallback / Plotly)
        "PANEL_RGBA": "rgba(28, 43, 87, 0.55)",  # glass fill (used with blur)
        "BORDER": "rgba(222,255,154,0.16)",      # 1px neon-lime border-glow
        "BORDER_STRONG": "rgba(222,255,154,0.44)",
        "ACCENT": "#DEFF9A",
        "ACCENT_DIM": "#9fc46a",
        "ACCENT_ON": "#08210c",
        "TEXT": "#eef3fa",
        "TEXT_MUTED": "#9aa9c4",
        "SHADOW_SOFT": "0 4px 16px rgba(4, 10, 32, 0.30)",
        "SHADOW_CARD": "0 10px 34px 0 rgba(4, 10, 32, 0.45)",
        "SHADOW_CARD_HOVER": "0 16px 46px 0 rgba(4, 10, 32, 0.60)",
        "GLOW": "0 0 0 1px rgba(222,255,154,0.06), 0 0 26px rgba(222,255,154,0.05)",
        # Neon-sign halo for the headline: tight core -> wide bloom.
        "HERO_GLOW": (
            "0 0 6px rgba(222,255,154,0.55),"
            "0 0 18px rgba(222,255,154,0.40),"
            "0 0 38px rgba(222,255,154,0.22)"
        ),
        "MATRIX_HEAD": "#ffffff",  # crisp white day/date labels on the ocean matrix
        "DANGER": "#ff9a9a",                  # soft red legible on the blue panel
        "DANGER_BG": "rgba(255, 120, 120, 0.12)",
        "DANGER_BORDER": "#ff9a9a",
    }


def build_css(theme: dict) -> str:
    """Cached wrapper: the CSS only depends on the theme."""
    return _build_css_cached(tuple(sorted(theme.items())))


@functools.lru_cache(maxsize=4)
def _build_css_cached(theme_items: tuple) -> str:
    return _build_css(dict(theme_items))


def _build_css(theme: dict) -> str:
    """
    Render the full <link> + <style> block for the given theme dict (as
    returned by get_theme). The caller is responsible for passing this to
    st.markdown(..., unsafe_allow_html=True).

    Everything is emitted as ONE flattened <style> block for efficient,
    single-injection styling. Glass surfaces share the `.glass` design via a
    common rule; entrance motion is a single `sd-fade-in` keyframe applied to
    every card; mobile-first rules live in the trailing @media queries.
    """
    BG = theme["BG"]
    APP_BG = theme["APP_BG"]
    PANEL = theme["PANEL"]
    PANEL_RGBA = theme["PANEL_RGBA"]
    BORDER = theme["BORDER"]
    BORDER_STRONG = theme["BORDER_STRONG"]
    ACCENT = theme["ACCENT"]
    ACCENT_DIM = theme["ACCENT_DIM"]
    ACCENT_ON = theme["ACCENT_ON"]
    TEXT = theme["TEXT"]
    TEXT_MUTED = theme["TEXT_MUTED"]
    SHADOW_SOFT = theme["SHADOW_SOFT"]
    SHADOW_CARD = theme["SHADOW_CARD"]
    SHADOW_CARD_HOVER = theme["SHADOW_CARD_HOVER"]
    GLOW = theme["GLOW"]
    HERO_GLOW = theme["HERO_GLOW"]
    MATRIX_HEAD = theme["MATRIX_HEAD"]
    DANGER = theme["DANGER"]
    DANGER_BG = theme["DANGER_BG"]
    DANGER_BORDER = theme["DANGER_BORDER"]

    return flatten_html(f"""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Outfit:wght@300;400;600&family=JetBrains+Mono:wght@400;500;600;700&display=swap">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
    <style>

    :root {{
        --ease-out: cubic-bezier(0.22, 1, 0.36, 1);  /* ease-out-quint: decelerate, no overshoot */
        --dur: 0.18s;                                  /* hover / state feedback (product register) */
        --dur-theme: 0.32s;                            /* background/color crossfade */
        --blur: 20px;                                  /* glassmorphism blur radius */
        --radius: 16px;
        --tap: 2.9rem;                                 /* min comfortable touch target (>= 44px) */
    }}

    /* ---- Entrance motion: cards fade + rise as the page settles ---------- */
    @keyframes sd-fade-in {{
        from {{ opacity: 0; transform: translateY(14px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes sd-fade-in-soft {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}

    html, body, [class*="css"] {{ direction: rtl; }}

    .stApp {{
        background: {APP_BG};
        background-attachment: fixed;
        color: {TEXT};
        font-family: 'Outfit', sans-serif;
        transition: background-color var(--dur-theme) var(--ease-out), color var(--dur-theme) var(--ease-out);
    }}

    /* Frosted header: on phones the page scrolls UNDER Streamlit's top bar,
       and with a transparent bar the content and toolbar icons overlapped. */
    header[data-testid="stHeader"] {{
        background: {BG}d9;   /* BG at ~85% opacity */
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }}
    #MainMenu {{ visibility: hidden; }}

    /* Shared glassmorphism surface: semi-transparent fill, deep blur, hairline
       neon-lime border-glow. Every card composes from this. */
    .sd-card, .sd-matrix-wrap, .sd-metric-card, .sd-empty, .sd-report-card,
    div[data-testid="stMetric"], div[class*="st-key-sd-chart-"] {{
        background: {PANEL_RGBA};
        border: 1px solid {BORDER};
        border-radius: var(--radius);
        backdrop-filter: blur(var(--blur)) saturate(140%);
        -webkit-backdrop-filter: blur(var(--blur)) saturate(140%);
        box-shadow: {SHADOW_SOFT};
        animation: sd-fade-in 0.45s var(--ease-out) both;
        transition: border-color var(--dur) var(--ease-out),
                    background-color var(--dur-theme) var(--ease-out);
    }}
    /* Cards are read-only, so no lift on hover -- just a quiet border cue. */
    .sd-metric-card:hover, .sd-report-card:hover {{
        border-color: {BORDER_STRONG};
    }}

    section[data-testid="stSidebar"] {{
        background: {PANEL_RGBA};
        border-left: 1px solid {BORDER};
        backdrop-filter: blur(var(--blur)) saturate(140%);
        -webkit-backdrop-filter: blur(var(--blur)) saturate(140%);
        transition: background-color var(--dur-theme) var(--ease-out), border-color var(--dur-theme) var(--ease-out);
    }}
    /* With the page in RTL, a collapsed sidebar is shifted the wrong way and
       its squeezed content showed as a narrow strip of vertical text over the
       page (mostly visible on phones). Hide it completely while collapsed. */
    section[data-testid="stSidebar"][data-collapsed="true"] {{
        visibility: hidden;
        overflow: hidden;
        border: none;
    }}
    section[data-testid="stSidebar"] * {{
        color: {TEXT} !important;
        transition: color var(--dur-theme) var(--ease-out);
    }}
    /* Text font for the sidebar -- but NOT for Streamlit's icon glyphs:
       overriding their font turned icons into raw names such as
       "keyboard_arrow_down" (expander arrow, sidebar collapse button). */
    section[data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]) {{
        font-family: 'Outfit', sans-serif;
    }}
    [data-testid="stIconMaterial"] {{
        font-family: 'Material Symbols Rounded' !important;
    }}

    /* Score pills (log form): the picked score lights up neon-lime. */
    section[data-testid="stSidebar"] .st-key-log_score button[aria-pressed="true"],
    section[data-testid="stSidebar"] .st-key-log_score button[aria-checked="true"] {{
        background: {ACCENT} !important;
        border-color: {ACCENT} !important;
        box-shadow: 0 0 12px {ACCENT}66;
    }}
    section[data-testid="stSidebar"] .st-key-log_score button[aria-pressed="true"] *,
    section[data-testid="stSidebar"] .st-key-log_score button[aria-checked="true"] * {{
        color: {ACCENT_ON} !important;
        font-weight: 700;
    }}
    section[data-testid="stSidebar"] .st-key-log_score button {{ min-width: 2.4rem; }}

    /* ---- Buttons: neon-lime, large touch targets ------------------------ */
    .stButton button, .stFormSubmitButton button,
    section[data-testid="stSidebar"] .stButton button,
    section[data-testid="stSidebar"] .stFormSubmitButton button {{
        background: {ACCENT};
        color: {ACCENT_ON} !important;
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        min-height: var(--tap);
        padding: 0.55rem 1.1rem;
        transition: transform var(--dur) var(--ease-out),
                    box-shadow var(--dur) var(--ease-out),
                    background-color var(--dur) var(--ease-out);
    }}
    .stButton button:hover, .stFormSubmitButton button:hover,
    section[data-testid="stSidebar"] .stButton button:hover,
    section[data-testid="stSidebar"] .stFormSubmitButton button:hover {{
        background: {ACCENT_DIM};
        transform: translateY(-1px);
        box-shadow: {SHADOW_SOFT}, 0 0 22px rgba(222,255,154,0.18);
    }}
    .stButton button:active, .stFormSubmitButton button:active {{ transform: translateY(0); }}
    .stButton button:focus-visible, .stFormSubmitButton button:focus-visible {{
        outline: 2px solid {ACCENT};
        outline-offset: 2px;
    }}

    /* ---- Sidebar input fields (select / date / time): deep-ocean glass --- */
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] div:has(input) {{
        background: #1a3263 !important;
        border-color: {BORDER} !important;
        border-radius: 10px;
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
    section[data-testid="stSidebar"] div[data-baseweb="input"],
    section[data-testid="stSidebar"] div[data-baseweb="base-input"],
    section[data-testid="stSidebar"] div[data-baseweb="input"] input {{
        background: rgba(30, 58, 110, 0.55) !important;
        border-color: {BORDER} !important;
        border-radius: 10px;
        transition: border-color var(--dur) var(--ease-out), box-shadow var(--dur) var(--ease-out);
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover,
    section[data-testid="stSidebar"] div[data-baseweb="input"]:hover {{
        border-color: {BORDER_STRONG} !important;
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within,
    section[data-testid="stSidebar"] div[data-baseweb="input"]:focus-within {{
        border-color: {ACCENT} !important;
        box-shadow: 0 0 0 1px {ACCENT}, 0 0 18px rgba(222,255,154,0.14);
    }}

    /* ---- Sidebar buttons: deep-ocean glass + lime outline -------------- */
    section[data-testid="stSidebar"] .stButton button,
    section[data-testid="stSidebar"] .stFormSubmitButton button {{
        background: linear-gradient(180deg, #1e3a6e 0%, #12285a 100%) !important;
        border: 1px solid {BORDER_STRONG} !important;
        box-shadow: {SHADOW_SOFT}, inset 0 1px 0 rgba(255,255,255,0.06);
    }}
    section[data-testid="stSidebar"] .stButton button *,
    section[data-testid="stSidebar"] .stFormSubmitButton button * {{
        color: {ACCENT} !important;
    }}
    section[data-testid="stSidebar"] .stButton button:hover,
    section[data-testid="stSidebar"] .stFormSubmitButton button:hover {{
        background: linear-gradient(180deg, #24467f 0%, #163066 100%) !important;
        border-color: {ACCENT} !important;
        box-shadow: {SHADOW_SOFT}, 0 0 22px rgba(222,255,154,0.20);
    }}

    /* ---- Forecast toolbar + report CTA: three distinct button roles ------ */
    /* Shared: icon + label centred with a steady gap, same height everywhere. */
    div.st-key-open_spot_map .stButton button,
    div.st-key-refresh_forecast .stButton button,
    div.st-key-generate_report .stButton button {{
        min-height: 3.1rem;
        border-radius: 14px;
        gap: 0.55rem;
        letter-spacing: 0.01em;
    }}
    div.st-key-open_spot_map [data-testid="stIconMaterial"],
    div.st-key-refresh_forecast [data-testid="stIconMaterial"],
    div.st-key-generate_report [data-testid="stIconMaterial"] {{
        font-size: 1.25rem;
        transition: transform 0.5s var(--ease-out), color var(--dur) var(--ease-out);
    }}

    /* 1. Spot picker -- reads as a selection FIELD: glass + lime hairline,
          label on the right, map pin in a lime chip. */
    div.st-key-open_spot_map .stButton button {{
        justify-content: flex-start;
        background: {PANEL_RGBA};
        backdrop-filter: blur(var(--blur)) saturate(140%);
        -webkit-backdrop-filter: blur(var(--blur)) saturate(140%);
        border: 1px solid {BORDER_STRONG};
        box-shadow: {SHADOW_SOFT}, inset 0 1px 0 rgba(255,255,255,0.05);
        padding-inline: 0.6rem 1rem;
    }}
    /* Content hugs the start (right, RTL) edge, like text in an input. */
    div.st-key-open_spot_map .stButton button > div,
    div.st-key-open_spot_map .stButton button > div > span {{
        width: 100%;
        justify-content: flex-start;
        gap: 0.7rem;
    }}
    /* Streamlit wraps the icon in a fixed 16px box -- let it fit the chip. */
    div.st-key-open_spot_map span:has(> [data-testid="stIconMaterial"]) {{
        width: auto;
        height: auto;
        flex-shrink: 0;
    }}
    div.st-key-open_spot_map .stButton button p {{
        color: {TEXT} !important;
        font-weight: 600;
        font-size: 1.02rem;
    }}
    div.st-key-open_spot_map [data-testid="stIconMaterial"] {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 2rem;
        min-width: 2rem;
        height: 2rem;
        flex-shrink: 0;
        line-height: 1;
        margin-inline: 0.15rem 0.2rem;  /* RTL: small gap from the edge; the flex gap spaces the text */
        color: {ACCENT_ON} !important;
        background: {ACCENT};
        border-radius: 10px;
        font-size: 1.15rem;
        box-shadow: 0 0 14px rgba(222,255,154,0.25);
    }}
    div.st-key-open_spot_map .stButton button:hover {{
        background: rgba(36, 70, 127, 0.62);
        border-color: {ACCENT};
        box-shadow: {SHADOW_SOFT}, 0 0 0 1px rgba(222,255,154,0.25), 0 0 22px rgba(222,255,154,0.14);
    }}
    div.st-key-open_spot_map .stButton button:hover [data-testid="stIconMaterial"] {{
        transform: rotate(-8deg) scale(1.06);
    }}

    /* 2. Refresh -- secondary: lime outline on glass, icon spins on hover. */
    div.st-key-refresh_forecast .stButton button {{
        background: rgba(222,255,154,0.06);
        border: 1px solid {ACCENT};
        box-shadow: inset 0 0 0 1px rgba(222,255,154,0.06);
    }}
    div.st-key-refresh_forecast .stButton button p,
    div.st-key-refresh_forecast [data-testid="stIconMaterial"] {{
        color: {ACCENT} !important;
        font-weight: 600;
    }}
    div.st-key-refresh_forecast .stButton button:hover {{
        background: rgba(222,255,154,0.14);
        box-shadow: 0 0 22px rgba(222,255,154,0.20);
    }}
    div.st-key-refresh_forecast .stButton button:hover [data-testid="stIconMaterial"] {{
        transform: rotate(-180deg);
    }}

    /* 3. Surf report -- the page's primary CTA: solid lime with a soft glow
          and a light sheen that sweeps across on hover. */
    div.st-key-generate_report .stButton button {{
        position: relative;
        overflow: hidden;
        min-height: 3.5rem;
        background: linear-gradient(135deg, #eaffb8 0%, {ACCENT} 45%, #c4ec7a 100%);
        border: none;
        box-shadow: {SHADOW_SOFT}, 0 0 0 1px rgba(222,255,154,0.35), 0 8px 28px rgba(222,255,154,0.18);
    }}
    div.st-key-generate_report .stButton button p,
    div.st-key-generate_report [data-testid="stIconMaterial"] {{
        color: {ACCENT_ON} !important;
        font-weight: 700;
        font-size: 1.08rem;
    }}
    div.st-key-generate_report .stButton button::after {{
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(105deg, transparent 35%, rgba(255,255,255,0.55) 50%, transparent 65%);
        transform: translateX(-120%);
        transition: transform 0.75s var(--ease-out);
        pointer-events: none;
    }}
    div.st-key-generate_report .stButton button:hover {{
        background: linear-gradient(135deg, #f0ffc8 0%, #e6ffaa 45%, {ACCENT} 100%);
        transform: translateY(-2px);
        box-shadow: {SHADOW_SOFT}, 0 0 0 1px {ACCENT}, 0 12px 36px rgba(222,255,154,0.32);
    }}
    div.st-key-generate_report .stButton button:hover::after {{ transform: translateX(120%); }}
    div.st-key-generate_report .stButton button:hover [data-testid="stIconMaterial"] {{
        transform: rotate(18deg) scale(1.12);
    }}
    div.st-key-generate_report .stButton button:active {{ transform: translateY(0) scale(0.99); }}

    @media (prefers-reduced-motion: reduce) {{
        div.st-key-open_spot_map [data-testid="stIconMaterial"],
        div.st-key-refresh_forecast [data-testid="stIconMaterial"],
        div.st-key-generate_report [data-testid="stIconMaterial"],
        div.st-key-generate_report .stButton button::after {{ transition: none; }}
        div.st-key-generate_report .stButton button:hover {{ transform: none; }}
    }}

    /* ---- Map dialog: ocean-navy panel instead of Streamlit's black ------ */
    div[data-testid="stDialog"] > div {{
        background: {PANEL} !important;
        border: 1px solid {BORDER};
    }}

    /* ---- Dialog title (map spot picker): pinned to the left ------------- */
    div[data-testid="stDialog"] *:has(> span.e1yteq8v0) {{
        direction: ltr;
        text-align: left;
    }}

    /* Field label shown above the spot-picker button */
    .sd-field-label {{
        font-size: 0.875rem;
        color: {TEXT};
        margin: 0 0 0.25rem 0;
        text-align: right;
    }}

    /* Toggle / inputs: comfortable tap area on touch screens */
    div[data-testid="stToggle"], label[data-baseweb="checkbox"] {{ min-height: var(--tap); }}
    div[data-testid="stToggle"] label {{ align-items: center; }}
    .stSlider [role="slider"] {{ transform: scale(1.15); }}

    /* ---- Editorial typography ------------------------------------------- */
    .sd-eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        color: {ACCENT};
        letter-spacing: 0.18em;
        text-transform: uppercase;
        font-size: 0.72rem;
        margin-bottom: 0.3rem;
    }}
    /* ---- Hero header: icon mark + eyebrow + wordmark + one-line sub ----- */
    .sd-hero {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1rem 2rem;
        margin: 0.4rem 0 1rem 0;
        animation: sd-fade-in-soft 0.5s var(--ease-out) both;
    }}
    .sd-hero-info {{ flex: 1 1 18rem; min-width: 0; text-align: right; }}
    .sd-hero-brand {{
        flex: 0 0 auto;
        margin-inline-start: auto;   /* RTL page -> pushes the brand to the left edge */
        display: flex;
        align-items: center;
        gap: 0.9rem;
        direction: ltr;              /* icon, then the Latin wordmark, left-to-right */
    }}
    .sd-hero-mark {{
        flex: 0 0 auto;
        width: 3.6rem;
        height: 3.6rem;
        border-radius: 14px;
        display: grid;
        place-items: center;
        background: {ACCENT};
        color: {ACCENT_ON};
        font-size: 1.6rem;
    }}
    .sd-hero-wordmark {{ text-align: left; }}
    .sd-hero-eyebrow {{
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        color: {TEXT_MUTED};
        margin-bottom: 0.1rem;
    }}
    .sd-hero-title {{
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: clamp(2.4rem, 7vw, 3.4rem);
        letter-spacing: -0.02em;
        line-height: 0.95;
        color: {TEXT};
    }}
    .sd-hero-tagline {{
        font-family: 'Syne', sans-serif;   /* same display font as "Score" */
        font-weight: 800;
        font-size: clamp(0.85rem, 2.2vw, 1.05rem);
        letter-spacing: 0.02em;
        line-height: 1.2;
        margin-top: 0.25rem;
        color: {TEXT_MUTED};
    }}
    .sd-hero-tagline span {{ color: {ACCENT}; }}
    .sd-hero-sub {{
        color: {TEXT_MUTED};
        font-size: 0.95rem;
        margin-top: 0.35rem;
    }}
    .sd-divider {{
        height: 1px;
        background: {BORDER};
        margin: 0.6rem 0 1.6rem 0;
    }}

    /* Section headings (#### in markdown): one consistent editorial style */
    [data-testid="stMarkdownContainer"] h4 {{
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1.1rem;
        color: {TEXT};
        margin: 1.4rem 0 0.4rem 0;
        padding: 0;
    }}
    .sd-card {{ padding: 1.1rem 1.3rem; }}

    /* ---- Chart cards: each Plotly chart sits in its own glass card ------ */
    div[class*="st-key-sd-chart-"] {{
        padding: 1.1rem 1.2rem 0.4rem 1.2rem;
        margin: 0.6rem 0 1rem 0;
        gap: 0.2rem;
    }}
    /* Plotly lays out its SVG assuming LTR; the app-wide RTL direction
       clipped axis ticks and scrambled mixed Hebrew/number labels. */
    .js-plotly-plot, .js-plotly-plot * {{ direction: ltr; }}
    /* Plotly paints a 3px backing line (in the background color -> white,
       since our charts are transparent) under the 1px crosshair. Hide it. */
    .js-plotly-plot line.spikeline[stroke-width="3"] {{ display: none; }}
    /* ---- Wind map card: stat row + onshore/offshore badge ---------------- */
    .sd-wind-info {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.6rem 1.6rem;
        margin: 0.2rem 0 0.7rem 0;
    }}
    .sd-wind-stat {{ display: flex; flex-direction: column; gap: 0.1rem; }}
    .sd-wind-k {{ font-size: 0.75rem; color: {TEXT_MUTED}; }}
    .sd-wind-v {{ font-family: 'Outfit', sans-serif; font-weight: 600; font-size: 1.05rem; color: {TEXT}; }}
    .sd-wind-badge {{
        margin-inline-start: auto;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid;
    }}
    .sd-wind-offshore {{ color: {ACCENT}; border-color: {ACCENT}; background: rgba(222,255,154,0.10); }}
    .sd-wind-onshore {{ color: {DANGER}; border-color: {DANGER_BORDER}; background: {DANGER_BG}; }}
    .sd-wind-cross {{ color: {TEXT_MUTED}; border-color: {BORDER}; background: rgba(158,176,201,0.10); }}
    /* Time slider reads left-to-right like a clock (the RTL page otherwise
       mirrors the end labels but not the track). */
    div[class*="st-key-sd-chart-day-windmap"] [data-testid="stSlider"] {{ direction: ltr; margin-top: 1.4rem; }}

    .sd-chart-title {{
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1.05rem;
        color: {TEXT};
        line-height: 1.3;
    }}
    .sd-chart-sub {{
        font-family: 'Outfit', sans-serif;
        font-size: 0.8rem;
        color: {TEXT_MUTED};
        margin-top: 0.15rem;
    }}

    /* ---- 7-day forecast matrix (horizontally scrollable on mobile) ------ */
    .sd-matrix-wrap {{
        /* LTR scroll container: the table itself is LTR (hours, then today,
           then the next days), so the scroll must start at the LEFT edge.
           Inherited RTL made phones open the matrix on the LAST day. */
        direction: ltr;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;   /* momentum scroll on iOS */
        padding: 0.6rem;
    }}
    /* thin, on-brand scrollbar for the matrix */
    .sd-matrix-wrap::-webkit-scrollbar {{ height: 8px; }}
    .sd-matrix-wrap::-webkit-scrollbar-track {{ background: transparent; }}
    .sd-matrix-wrap::-webkit-scrollbar-thumb {{
        background: {BORDER_STRONG};
        border-radius: 999px;
    }}
    table.sd-matrix {{
        border-collapse: separate;
        border-spacing: 6px;
        width: 100%;
        direction: ltr;
        font-family: 'JetBrains Mono', monospace;
    }}
    table.sd-matrix th {{
        color: {TEXT_MUTED};
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 6px 10px;
        text-align: center;
        border: none;   /* kill Streamlit's default header underline */
    }}
    table.sd-matrix td {{ border: none; }}
    table.sd-matrix th.sd-hourcol {{
        color: {ACCENT};
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.05em;
        position: sticky;
        left: 0;                              /* keep hour labels pinned while scrolling */
        background: {PANEL};
        box-shadow: -6px 0 0 {PANEL}, 6px 0 0 {PANEL};  /* hide cells peeking through the gaps */
        z-index: 1;
    }}
    table.sd-matrix td {{
        text-align: center;
        border-radius: 10px;
        padding: 10px 6px;
        min-width: 84px;
        font-size: 0.86rem;
        font-weight: 600;
        line-height: 1.25;
        transition: transform var(--dur) var(--ease-out), box-shadow var(--dur) var(--ease-out), background-color var(--dur) var(--ease-out);
    }}
    table.sd-matrix td .sd-score {{ display: block; font-size: 1.05rem; font-weight: 700; }}
    table.sd-matrix td .sd-height {{ display: block; font-size: 0.72rem; opacity: 0.85; font-weight: 500; }}

    .sd-legend {{
        direction: rtl;
        display: flex;
        gap: 1.2rem;
        margin-top: 0.9rem;
        flex-wrap: wrap;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: {TEXT_MUTED};
        direction: ltr;
    }}
    .sd-legend span.sd-swatch {{
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 3px;
        margin-inline-end: 6px;
        vertical-align: middle;
    }}

    /* ---- "Now" mini dashboard (overview) --------------------------------- */
    .sd-now {{
        background: {PANEL_RGBA};
        border: 1px solid {BORDER};
        border-radius: 18px;
        padding: 1.2rem 1.3rem 1rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        animation: sd-fade-in-soft 0.5s var(--ease-out) both;
    }}
    .sd-now-top {{ display: flex; align-items: center; gap: 1.1rem; }}
    .sd-now-gauge-wrap {{ position: relative; width: 92px; height: 92px; flex: 0 0 92px; }}
    .sd-now-gauge {{ width: 100%; height: 100%; transform: rotate(-90deg); }}
    .sd-now-gauge-bg {{ fill: none; stroke: rgba(130,145,171,0.18); stroke-width: 7; }}
    .sd-now-gauge-fg {{
        fill: none; stroke-width: 7; stroke-linecap: round;
        filter: drop-shadow(0 0 6px rgba(222,255,154,0.35));
        transition: stroke-dasharray 0.8s var(--ease-out);
    }}
    .sd-now-score {{
        position: absolute; inset: 0;
        display: flex; flex-direction: column; align-items: center; justify-content: center; line-height: 1;
        direction: ltr; font-family: 'JetBrains Mono', monospace; color: {TEXT};
    }}
    .sd-now-score span {{ font-size: 1.45rem; font-weight: 700; }}
    .sd-now-score small {{ font-size: 0.68rem; color: {TEXT_MUTED}; margin-top: 3px; }}
    .sd-now-head {{ min-width: 0; }}
    .sd-now-title {{ font-size: 0.85rem; color: {TEXT_MUTED}; letter-spacing: 0.02em; }}
    .sd-now-tier {{ font-family: 'Syne', sans-serif; font-weight: 800; font-size: 1.7rem; line-height: 1.15; }}
    .sd-now-chips {{ margin-top: 0.35rem; }}
    .sd-now-chip {{
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        font-size: 0.8rem; font-weight: 600;
        background: rgba(158,176,201,0.12); color: {TEXT_MUTED}; border: 1px solid {BORDER};
    }}
    .sd-now-chip.sd-up {{ background: rgba(222,255,154,0.14); color: {ACCENT}; border-color: {ACCENT}; }}
    .sd-now-chip.sd-down {{ background: {DANGER_BG}; color: {DANGER}; border-color: {DANGER_BORDER}; }}

    .sd-now-grid {{
        display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0.55rem;
        margin: 1.05rem 0 0.95rem;
    }}
    .sd-now-stat {{
        background: rgba(255,255,255,0.03); border: 1px solid {BORDER};
        border-radius: 12px; padding: 0.55rem 0.7rem; min-width: 0;
    }}
    .sd-now-k {{ font-size: 0.75rem; color: {TEXT_MUTED}; white-space: nowrap; }}
    .sd-now-k i {{ color: {ACCENT}; margin-left: 0.35rem; font-size: 0.75rem; }}
    .sd-now-v {{
        font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 1.05rem;
        color: {TEXT}; margin-top: 0.15rem; white-space: nowrap;
    }}
    .sd-now-s {{ font-size: 0.7rem; color: {TEXT_MUTED}; margin-top: 0.1rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

    .sd-now-today {{ border-top: 1px solid {BORDER}; padding-top: 0.85rem; }}
    .sd-now-verdict {{ display: flex; gap: 0.6rem; align-items: flex-start; font-size: 0.95rem; color: {TEXT}; line-height: 1.6; }}
    .sd-now-verdict i {{ color: {ACCENT}; margin-top: 0.3rem; }}
    .sd-now-verdict b {{ font-family: 'JetBrains Mono', monospace; color: {ACCENT}; }}
    .sd-now-pill {{
        display: inline-block; padding: 0 0.45rem; border-radius: 999px; margin: 0 0.15rem;
        background: rgba(222,255,154,0.14); color: {ACCENT};
        font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; font-weight: 700;
    }}
    .sd-now-strip {{ display: flex; align-items: flex-end; gap: 3px; height: 64px; margin-top: 0.9rem; padding-top: 14px; }}
    .sd-now-bar {{ position: relative; flex: 1 1 0; height: 100%; display: flex; align-items: flex-end; }}
    .sd-now-bar span {{ display: block; width: 100%; border-radius: 3px 3px 1px 1px; transition: height 0.6s var(--ease-out); }}
    .sd-now-bar.sd-night span {{ opacity: 0.25; }}
    .sd-now-bar.sd-past span {{ filter: saturate(0.5) brightness(0.8); }}
    .sd-now-bar.sd-is-now span {{ outline: 2px solid {TEXT}; outline-offset: 1px; }}
    .sd-now-bar.sd-is-now::after {{
        content: ""; position: absolute; left: 50%; bottom: -7px; transform: translateX(-50%);
        width: 5px; height: 5px; border-radius: 50%; background: {TEXT};
    }}
    .sd-now-bar.sd-is-best::before {{
        content: "★"; position: absolute; left: 50%; top: -14px; transform: translateX(-50%);
        font-size: 0.75rem; color: {ACCENT}; text-shadow: 0 0 8px rgba(222,255,154,0.7);
    }}
    .sd-now-ticks {{ position: relative; height: 16px; margin-top: 9px; }}
    .sd-now-ticks span {{
        position: absolute; transform: translateX(-50%);
        font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: {TEXT_MUTED};
    }}
    .sd-now-ticks span:first-child {{ transform: none; }}
    .sd-now-ticks span:last-child {{ transform: translateX(-100%); }}
    .sd-now-legend {{ font-size: 0.7rem; color: {TEXT_MUTED}; margin-top: 0.35rem; opacity: 0.8; }}

    .sd-trend-badge {{
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 0.8rem;
        animation: sd-fade-in-soft 0.5s var(--ease-out) both;
    }}
    .sd-trend-up {{ background: rgba(222,255,154,0.16); color: {ACCENT}; border: 1px solid {ACCENT}; }}
    .sd-trend-down {{ background: {DANGER_BG}; color: {DANGER}; border: 1px solid {DANGER_BORDER}; }}
    .sd-trend-flat {{ background: rgba(158,176,201,0.12); color: {TEXT_MUTED}; border: 1px solid {BORDER}; }}

    /* ---- Metric widgets & custom metric cards --------------------------- */
    div[data-testid="stMetric"] {{ padding: 0.8rem 1rem; }}
    div[data-testid="stMetric"] label {{ color: {TEXT_MUTED} !important; }}
    div[data-testid="stMetric"] div {{ color: {ACCENT} !important; }}

    .sd-metric-card {{ padding: 0.9rem 1.1rem; margin-bottom: 0.6rem; }}
    .sd-metric-icon {{
        font-size: 1.05rem;
        color: {ACCENT};
        margin-bottom: 0.35rem;
    }}
    .sd-metric-label {{
        font-family: 'Outfit', sans-serif;
        font-size: 0.78rem;
        color: {TEXT_MUTED};
        margin-bottom: 0.25rem;
    }}
    .sd-metric-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.35rem;
        font-weight: 700;
        color: {TEXT};
    }}

    .stTabs [data-baseweb="tab-list"] {{ gap: 0.5rem; }}

    .sd-empty {{
        padding: 2.2rem;
        text-align: center;
        color: {TEXT_MUTED};
        border-style: dashed;
    }}
    .sd-empty b {{ color: {ACCENT}; }}

    .sd-report-card {{
        border: 1px solid {ACCENT};
        padding: 1.3rem 1.5rem;
        font-size: 1.02rem;
        line-height: 1.7;
        color: {TEXT};
    }}
    .sd-report-card .sd-report-emoji {{ font-size: 1.4rem; margin-left: 0.4rem; }}

    code {{ color: {ACCENT} !important; }}

    /* --------------------------------------------------------------------- */
    /* Drill-down: clickable matrix day headers                              */
    /* The day <th> wraps an <a class="sd-day-link" href="?day=N">, so the   */
    /* glass table HTML stays untouched -- the link just looks like the      */
    /* existing header text, with a lime hover glow for affordance.          */
    /* --------------------------------------------------------------------- */
    /* Container-scoped + !important so this beats Streamlit's default markdown
       <a> styling (its selector is more specific than a bare class, which is
       why the link color/underline survived before). */
    [data-testid="stMarkdownContainer"] a.sd-day-link,
    .sd-day-link {{
        color: {MATRIX_HEAD} !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.02em;
        line-height: 1.15;
        text-decoration: none !important;   /* no underline under the day/date */
        border-bottom: none !important;     /* ...and no border-style underline */
        display: block;
        cursor: pointer;
        /* Reads as a small glass button, same family as the page buttons. */
        border-radius: 12px;
        padding: 6px 6px;
        background: rgba(222,255,154,0.04);
        border: 1px solid {BORDER} !important;
        transition: color var(--dur) var(--ease-out),
                    background-color var(--dur) var(--ease-out),
                    border-color var(--dur) var(--ease-out),
                    box-shadow var(--dur) var(--ease-out),
                    transform var(--dur) var(--ease-out);
    }}
    [data-testid="stMarkdownContainer"] a.sd-day-link:hover,
    .sd-day-link:hover {{
        color: {ACCENT} !important;
        text-decoration: none !important;
        background: rgba(222,255,154,0.12);
        border-color: {ACCENT} !important;
        box-shadow: 0 0 18px rgba(222,255,154,0.18);
        transform: translateY(-1px);
    }}
    .sd-day-link:active {{ transform: translateY(0) scale(0.98); }}
    /* Today: lime outline so the starting column is obvious at a glance. */
    .sd-day-link.sd-day-today {{
        color: {ACCENT} !important;
        border-color: {BORDER_STRONG} !important;
        background: rgba(222,255,154,0.08);
    }}
    .sd-day-link:focus-visible {{
        outline: 2px solid {ACCENT};
        outline-offset: 2px;
    }}

    /* --------------------------------------------------------------------- */
    /* Detail view: editorial title + ghost icon-link navigation            */
    /* --------------------------------------------------------------------- */
    .sd-detail-title {{
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: clamp(1.4rem, 5vw, 2rem);
        letter-spacing: 0.04em;
        text-transform: uppercase;
        line-height: 1.15;
        color: {TEXT};
        margin: 0.2rem 0 0.15rem 0;
        animation: sd-fade-in-soft 0.5s var(--ease-out) both;
    }}
    .sd-detail-sub {{
        color: {TEXT_MUTED};
        font-size: 0.9rem;
        margin-bottom: 0.4rem;
        animation: sd-fade-in-soft 0.5s var(--ease-out) 0.05s both;
    }}

    /* Overview <-> day-view switch (see _VIEW_SWITCH in surf_app.py): while
       body.sd-switching is set, hide the OLD view's leftovers below the
       toolbar, so the old matrix never shows under the new day's title.
       visibility (not display) keeps their space -> no layout jump. */
    .st-key-sd_view_switch {{ display: none; }}
    /* (The day-nav row is exempt: it stays put while flipping days.) */
    body.sd-switching [data-testid="stLayoutWrapper"]:has(.st-key-refresh_forecast) ~ [data-stale="true"]:not(:has(.st-key-nav_back)),
    body.sd-switching [data-testid="stLayoutWrapper"]:has(.st-key-refresh_forecast) ~ :not(:has(.st-key-nav_back)) [data-stale="true"] {{
        visibility: hidden;
    }}

    /* Detail-view nav (Back / Prev / Next) -- same family as the forecast
       toolbar: Back = glass field with a lime icon chip (like the spot
       picker), Prev/Next = lime-outline secondaries (like Refresh). */
    div.st-key-nav_back .stButton button,
    div.st-key-nav_prev .stButton button,
    div.st-key-nav_next .stButton button {{
        min-height: 3.1rem;
        border-radius: 14px;
        gap: 0.55rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }}
    div.st-key-nav_back [data-testid="stIconMaterial"],
    div.st-key-nav_prev [data-testid="stIconMaterial"],
    div.st-key-nav_next [data-testid="stIconMaterial"] {{
        font-size: 1.3rem;
        transition: transform var(--dur) var(--ease-out);
    }}

    div.st-key-nav_back .stButton button {{
        background: {PANEL_RGBA};
        backdrop-filter: blur(var(--blur)) saturate(140%);
        -webkit-backdrop-filter: blur(var(--blur)) saturate(140%);
        border: 1px solid {BORDER_STRONG};
        box-shadow: {SHADOW_SOFT}, inset 0 1px 0 rgba(255,255,255,0.05);
    }}
    div.st-key-nav_back .stButton button p {{ color: {TEXT} !important; }}
    div.st-key-nav_back span:has(> [data-testid="stIconMaterial"]) {{
        width: auto; height: auto; flex-shrink: 0;
    }}
    div.st-key-nav_back [data-testid="stIconMaterial"] {{
        display: inline-flex; align-items: center; justify-content: center;
        width: 1.9rem; min-width: 1.9rem; height: 1.9rem; flex-shrink: 0; line-height: 1;
        color: {ACCENT_ON} !important;
        background: {ACCENT};
        border-radius: 9px;
        font-size: 1.1rem;
        box-shadow: 0 0 14px rgba(222,255,154,0.22);
    }}
    div.st-key-nav_back .stButton button:hover {{
        background: rgba(36, 70, 127, 0.62);
        border-color: {ACCENT};
        box-shadow: {SHADOW_SOFT}, 0 0 0 1px rgba(222,255,154,0.25), 0 0 22px rgba(222,255,154,0.14);
    }}
    div.st-key-nav_back .stButton button:hover [data-testid="stIconMaterial"] {{ transform: scale(1.08); }}

    div.st-key-nav_prev .stButton button,
    div.st-key-nav_next .stButton button {{
        background: rgba(222,255,154,0.06);
        border: 1px solid {ACCENT};
        box-shadow: inset 0 0 0 1px rgba(222,255,154,0.06);
    }}
    div.st-key-nav_prev .stButton button p, div.st-key-nav_prev [data-testid="stIconMaterial"],
    div.st-key-nav_next .stButton button p, div.st-key-nav_next [data-testid="stIconMaterial"] {{
        color: {ACCENT} !important;
    }}
    div.st-key-nav_prev .stButton button:hover:not(:disabled),
    div.st-key-nav_next .stButton button:hover:not(:disabled) {{
        background: rgba(222,255,154,0.14);
        box-shadow: 0 0 22px rgba(222,255,154,0.20);
    }}
    /* Chevron nudges toward where it will take you. */
    div.st-key-nav_prev .stButton button:hover:not(:disabled) [data-testid="stIconMaterial"] {{ transform: translateX(3px); }}
    div.st-key-nav_next .stButton button:hover:not(:disabled) [data-testid="stIconMaterial"] {{ transform: translateX(-3px); }}
    div.st-key-nav_prev .stButton button:disabled,
    div.st-key-nav_next .stButton button:disabled {{
        background: transparent;
        border: 1px dashed {BORDER_STRONG};
        box-shadow: none;
        opacity: 0.45;
        transform: none;
        cursor: not-allowed;
    }}
    div.st-key-nav_prev .stButton button:disabled p, div.st-key-nav_prev .stButton button:disabled [data-testid="stIconMaterial"],
    div.st-key-nav_next .stButton button:disabled p, div.st-key-nav_next .stButton button:disabled [data-testid="stIconMaterial"] {{
        color: {TEXT_MUTED} !important;
    }}

    /* --------------------------------------------------------------------- */
    /* Mobile-first responsiveness                                           */
    /* --------------------------------------------------------------------- */
    @media (max-width: 640px) {{
        /* Tighten the page gutters so cards get more width on phones. */
        .block-container {{ padding-left: 1rem !important; padding-right: 1rem !important; padding-top: 3rem !important; }}

        /* Force st.columns to stack vertically instead of squishing side by
           side. Covers both the modern (stColumn) and legacy (column) ids. */
        div[data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
            gap: 0.6rem !important;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }}

        /* Metric cards are short: show them two per row instead of one. */
        div[data-testid="stHorizontalBlock"]:has(.sd-metric-card) > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"]:has(.sd-metric-card) > div[data-testid="column"] {{
            flex: 1 1 calc(50% - 0.6rem) !important;
            width: calc(50% - 0.6rem) !important;
            min-width: calc(50% - 0.6rem) !important;
        }}

        /* Lighter ocean on phones. The desktop backdrop relies on
           background-attachment: fixed, which phone browsers ignore -- the
           glows then stretch over the whole (very long) page and the screen
           shows mostly the darkest navy. Phones get a brighter base and
           glows sized to the screen instead. Desktop is unchanged. */
        .stApp {{
            background:
                radial-gradient(520px 380px at 88% 0px, rgba(56,140,205,0.42), transparent 70%),
                radial-gradient(440px 320px at 8% 0px, rgba(222,255,154,0.10), transparent 70%),
                linear-gradient(180deg, #1a2e5e 0%, #172a57 45%, #19315f 100%) !important;
            background-attachment: scroll !important;
        }}
        header[data-testid="stHeader"] {{ background: rgba(34, 58, 112, 0.78); }}
        /* keep glass cards distinct on the lighter backdrop */
        .sd-now, .sd-card, .sd-metric-card,
        div[class*="st-key-sd-chart"] {{ background: rgba(34, 52, 102, 0.62); }}

        /* "Now" dashboard on phones: 3 stats per row, smaller gauge. */
        .sd-now {{ padding: 1rem 0.95rem 0.85rem; }}
        .sd-now-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.45rem; }}
        .sd-now-stat {{ padding: 0.5rem 0.55rem; }}
        .sd-now-v {{ font-size: 0.95rem; }}
        .sd-now-gauge-wrap {{ width: 80px; height: 80px; flex-basis: 80px; }}
        .sd-now-score span {{ font-size: 1.25rem; }}
        .sd-now-tier {{ font-size: 1.45rem; }}
        .sd-now-strip {{ gap: 2px; }}

        /* Day navigation: "back to overview" full width, prev/next side by side. */
        div[data-testid="stHorizontalBlock"]:has(.st-key-nav_prev) > div[data-testid="stColumn"]:not(:first-child) {{
            flex: 1 1 calc(50% - 0.6rem) !important;
            width: calc(50% - 0.6rem) !important;
            min-width: calc(50% - 0.6rem) !important;
        }}

        .sd-card {{ padding: 1rem 1.05rem; }}
        .sd-report-card {{ padding: 1.05rem 1.15rem; }}
        .sd-hero {{ gap: 0.8rem; flex-direction: column; align-items: stretch; }}
        .sd-hero-brand {{ order: -1; align-self: flex-end; margin-inline-start: 0; }}  /* top, left edge */
        .sd-hero-info {{ flex: 0 0 auto; }}
        .sd-hero-mark {{ width: 2.8rem; height: 2.8rem; font-size: 1.25rem; border-radius: 12px; }}
        .sd-hero-sub {{ font-size: 0.88rem; }}

        /* Keep the matrix compact + scrollable rather than overflowing. */
        table.sd-matrix {{ border-spacing: 4px; }}
        table.sd-matrix td {{ min-width: 68px; padding: 9px 5px; }}
        .sd-metric-value {{ font-size: 1.2rem; }}
    }}

    /* Slightly softer stacking on small tablets. */
    @media (min-width: 641px) and (max-width: 900px) {{
        table.sd-matrix td {{ min-width: 76px; }}
    }}

    /* --------------------------------------------------------------------- */
    /* Respect reduced-motion: disable entrance + hover motion.              */
    /* --------------------------------------------------------------------- */
    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
            transition-duration: 0.01ms !important;
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
        }}
        .sd-card, .sd-matrix-wrap, .sd-metric-card, .sd-empty, .sd-report-card,
        div[data-testid="stMetric"], .sd-hero, .sd-trend-badge,
        div[class*="st-key-sd-chart-"] {{
            animation: none !important;
        }}
        .stButton button:hover, .stFormSubmitButton button:hover {{
            transform: none !important;
        }}
    }}
    </style>
    """)


def render_metric_card(icon_class: str, label: str, value: str) -> None:
    """
    Render a metric as a custom glass card with a FontAwesome icon, instead
    of the plain st.metric widget. This is the injection point for
    Lucide/FontAwesome-style icons: swap `icon_class` for any FontAwesome
    class (e.g. "fa-solid fa-wind") or point the CDN link in build_css()
    to a different icon set and adjust the class names accordingly.
    """
    st.markdown(
        flatten_html(f"""
        <div class="sd-metric-card">
            <div class="sd-metric-icon"><i class="{icon_class}"></i></div>
            <div class="sd-metric-label">{label}</div>
            <div class="sd-metric-value">{value}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def chart_header(title: str, subtitle: str = "") -> None:
    """Title + one-line subtitle at the top of a chart's glass card."""
    sub = f'<div class="sd-chart-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="sd-chart-title">{title}</div>{sub}',
        unsafe_allow_html=True,
    )
