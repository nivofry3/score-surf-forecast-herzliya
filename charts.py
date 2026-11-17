"""
charts.py
=========
Plotly figure builders for the surf dashboard, in one consistent modern style.

Design rules applied everywhere:
- One y-scale per plot. Score (0-10) and wave height (m) are different
  units, so they are stacked as two panels sharing one time axis (with one
  shared hover readout) instead of a misleading dual-axis chart.
- 2px smoothed lines, a soft vertical gradient wash under each line,
  hairline solid gridlines, no axis lines/zero-lines, no modebar.
- Crosshair + a single unified tooltip listing every series at that hour.
- Selective labels: only the peak of each series is marked and labelled.
- Transparent background: the chart sits inside a glass card (see the
  `st-key-sd-chart-*` rule in styles.py), so it inherits the theme surface.

Series colors are tuned (lightness band, chroma, colorblind separation,
contrast) for the ocean-blue surface. The score keeps the
brand accent; it is always the only series in its panel.
"""

import pandas as pd
import plotly.graph_objects as go

# Plotly config shared by every chart: no floating toolbar, no logo.
PLOTLY_CONFIG = {"displayModeBar": False, "displaylogo": False, "responsive": True}

# Series colors, tuned for the ocean-blue surface (#1c2b57).
_SERIES = {"score": "#DEFF9A", "wave": "#5fa2f5", "wind": "#34c0a0"}

GOOD_SCORE = 6.5  # lower edge of the "good" tier in the forecast matrix


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _palette(theme: dict) -> dict:
    colors = dict(_SERIES)
    colors.update(
        surface=theme["PANEL"],
        text=theme["TEXT"],
        muted=theme["TEXT_MUTED"],
        grid="rgba(231,237,246,0.08)",
        spike="rgba(231,237,246,0.38)",
    )
    return colors


def _gradient_line(x, y, color, name, hover_fmt, unit, smoothing=0.5):
    return go.Scatter(
        x=x,
        y=y,
        name=name,
        mode="lines",
        line=dict(color=color, width=2, shape="spline", smoothing=smoothing),
        fill="tozeroy",
        fillgradient=dict(
            type="vertical",
            colorscale=[[0.0, _rgba(color, 0.0)], [1.0, _rgba(color, 0.22)]],
        ),
        hovertemplate=f"{name}: %{{y:{hover_fmt}}}{unit}<extra></extra>",
    )


def _peak_marker(fig, x, y, color, surface, text_color, label, yaxis="y"):
    """Ringed dot on the series maximum + a small label in text ink."""
    idx = int(pd.Series(y).reset_index(drop=True).idxmax())
    px, py = list(x)[idx], list(y)[idx]
    fig.add_trace(
        go.Scatter(
            x=[px], y=[py], mode="markers", showlegend=False, hoverinfo="skip",
            yaxis=yaxis,
            marker=dict(size=10, color=color, line=dict(color=surface, width=2)),
        )
    )
    fig.add_annotation(
        x=px, y=py, xref="x", yref=yaxis, text=label, showarrow=False, yshift=16,
        font=dict(size=11, color=text_color, family="Outfit"),
    )


def _base_layout(fig, c, height):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color=c["muted"], size=12),
        # Fixed left gutter: Plotly can measure tick labels before the web
        # font loads and then clip their first digit.
        margin=dict(l=44, r=8, t=28, b=8),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=c["surface"], bordercolor=c["grid"],
            font=dict(family="Outfit, sans-serif", color=c["text"], size=12),
        ),
        showlegend=False,
        # Touch-friendly: no drag-to-zoom. On phones a vertical swipe over a
        # chart used to zoom into it instead of scrolling the page.
        dragmode=False,
    )
    fig.update_xaxes(
        fixedrange=True,
        tickangle=0,
        showgrid=False, showline=False, zeroline=False,
        tickfont=dict(size=11, color=c["muted"]),
        hoverformat="%d/%m · %H:%M",
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikethickness=1, spikedash="solid", spikecolor=c["spike"],
    )
    fig.update_yaxes(
        fixedrange=True,
        showgrid=True, gridcolor=c["grid"], gridwidth=1, griddash="solid",
        showline=False, zeroline=False, rangemode="tozero",
        tickfont=dict(size=11, color=c["muted"]),
        automargin=False, ticklabelstandoff=6,
    )


def _hour_ticks(fig, labels, max_ticks: int = 6):
    """Show every n-th hour label (e.g. 06:00, 09:00 ...) so they fit flat on a phone."""
    labels = list(labels)
    if not labels:
        return
    step = max(1, -(-len(labels) // max_ticks))  # ceil division
    fig.update_xaxes(tickmode="array", tickvals=labels[::step], ticktext=labels[::step])


def _panel_title(fig, text, color, c, yref):
    """Small panel heading: a colored line-key + the series name in text ink."""
    fig.add_annotation(
        xref="paper", yref=yref, x=1, y=1, xanchor="right", yanchor="bottom",
        yshift=4, showarrow=False, align="right",
        text=f"{text} <span style='color:{color}'>━━</span>",
        font=dict(size=12, color=c["text"], family="Outfit"),
    )


def score_and_wave_figure(x, scores, waves, theme: dict, *, multi_day: bool = False) -> go.Figure:
    """
    Two stacked panels on one shared time axis:
      top    - predicted personal score (0-10), with the "good" zone shaded
      bottom - wave height (m)
    One unified tooltip shows both values for the hovered hour.
    """
    c = _palette(theme)
    if multi_day:
        x = pd.to_datetime(pd.Series(x)).reset_index(drop=True)
    else:
        x = pd.Series(list(x))
    scores = pd.Series(list(scores), dtype=float)
    waves = pd.Series(list(waves), dtype=float)

    # Both panels sit on ONE x-axis ("x") with two y-axes stacked by domain.
    # (make_subplots would create x + x2, and Plotly only merges hover readouts
    # across panels that share the very same x-axis.)
    fig = go.Figure()
    fig.add_trace(_gradient_line(x, scores, c["score"], "ציון חזוי", ".1f", ""))
    wave_trace = _gradient_line(x, waves, c["wave"], "גובה גל (מ')", ".2f", "")
    wave_trace.update(yaxis="y2")
    fig.add_trace(wave_trace)

    # "Good" zone on the score panel -- a faint wash, not a loud block.
    fig.add_shape(
        type="rect", xref="x domain", yref="y", x0=0, x1=1, y0=GOOD_SCORE, y1=10,
        line_width=0, layer="below", fillcolor=_rgba(c["score"], 0.06),
    )
    fig.add_annotation(
        xref="x domain", yref="y", x=0, y=10, xanchor="left", yanchor="top",
        text="אזור טוב", showarrow=False, font=dict(size=10, color=c["muted"]),
    )

    fmt_x = (lambda v: v.strftime("%d/%m %H:%M")) if multi_day else (lambda v: str(v))
    _peak_marker(
        fig, x, scores, c["score"], c["surface"], c["text"],
        f"{scores.max():.1f} · {fmt_x(x[int(scores.idxmax())])} · שיא", yaxis="y",
    )
    _peak_marker(
        fig, x, waves, c["wave"], c["surface"], c["text"],
        f"{waves.max():.2f} m", yaxis="y2",
    )

    # Declare both y-axes BEFORE the shared styling, so yaxis2 gets it too.
    fig.update_layout(
        yaxis=dict(domain=[0.50, 1.0], range=[0, 10.4], tickvals=[0, 2, 4, 6, 8, 10]),
        yaxis2=dict(domain=[0.0, 0.36], nticks=4),
        xaxis=dict(anchor="y2"),
        hoversubplots="axis",  # one tooltip lists score AND wave height
    )
    _base_layout(fig, c, height=430 if multi_day else 400)
    _panel_title(fig, "ציון חזוי (0-10)", c["score"], c, "y domain")
    _panel_title(fig, "גובה גל (מ')", c["wave"], c, "y2 domain")

    if multi_day:
        # Day boundaries: hairline separators + weekday/date tick labels.
        heb_days = ["שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת", "ראשון"]
        midnights = pd.date_range(x.min().normalize(), x.max().normalize(), freq="D")
        for m in midnights[1:]:
            fig.add_shape(
                type="line", xref="x", yref="paper", x0=m, x1=m, y0=0, y1=1,
                line=dict(width=1, color=c["grid"]), layer="below",
            )
        noon = midnights + pd.Timedelta(hours=12)
        fig.update_xaxes(
            tickvals=list(noon),
            ticktext=[f"{heb_days[d.weekday()]}<br>{d.strftime('%d/%m')}" for d in noon],
        )
    else:
        _hour_ticks(fig, list(x))

    return fig


def wind_figure(hours, wind_speed, wind_gusts, theme: dict) -> go.Figure:
    """
    Wind speed (line) over gusts (thin rounded columns), both in knots -- the
    same unit, so one axis is correct here. Legend + unified tooltip.
    """
    c = _palette(theme)
    hours = list(hours)
    wind_speed = pd.Series(list(wind_speed), dtype=float)
    wind_gusts = pd.Series(list(wind_gusts), dtype=float)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=hours, y=wind_gusts, name="משבים",
            marker=dict(color=_rgba(c["wind"], 0.28), line=dict(width=0)),
            hovertemplate="משבים: %{y:.0f} קשר<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours, y=wind_speed, name="רוח", mode="lines",
            line=dict(color=c["wind"], width=2, shape="spline", smoothing=0.5),
            hovertemplate="רוח: %{y:.0f} קשר<extra></extra>",
        )
    )
    _peak_marker(
        fig, hours, wind_gusts, c["wind"], c["surface"], c["text"],
        f"{wind_gusts.max():.0f} kn · משב שיא",
    )

    _base_layout(fig, c, height=300)
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h", x=1, xanchor="right", y=1.08, yanchor="bottom",
            font=dict(size=12, color=c["text"]), bgcolor="rgba(0,0,0,0)",
        ),
        bargap=0.5,
        barcornerradius=4,
        margin=dict(l=44, r=8, t=40, b=8),
    )
    fig.update_yaxes(nticks=5)
    _hour_ticks(fig, hours)
    return fig


# ---------------------------------------------------------------------------
# Wind direction helpers (the animated map lives in wind_map_component.py)
# ---------------------------------------------------------------------------
HEB_COMPASS = ["צפון", "צפון-מזרח", "מזרח", "דרום-מזרח", "דרום", "דרום-מערב", "מערב", "צפון-מערב"]


def compass_hebrew(degrees: float) -> str:
    """Compass bearing -> one of 8 Hebrew direction names."""
    return HEB_COMPASS[int((float(degrees) % 360) / 45 + 0.5) % 8]


def wind_relative_to_shore(wind_from_deg: float, shore_facing_deg: float) -> tuple:
    """
    Classify wind against the beach. `shore_facing_deg` is the direction the
    beach faces out to sea (Herzliya ~ west). Wind blowing FROM the sea is
    onshore, FROM the land is offshore, anything in between is cross-shore.
    Returns (key, hebrew_label).
    """
    diff = abs((float(wind_from_deg) - float(shore_facing_deg) + 180) % 360 - 180)
    if diff <= 45:
        return "onshore", "רוח ים (Onshore) — מבלגנת את הגל"
    if diff >= 135:
        return "offshore", "רוח יבשה (Offshore) — מסדרת את הגל"
    return "cross", "רוח צד (Cross-shore)"
