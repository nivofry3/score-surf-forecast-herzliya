"""
wind_map_component.py
=====================
Beach map with a wind arrow that ROTATES SMOOTHLY when the hour changes.

Why a custom component (CCv2) instead of a Plotly map: Plotly redraws the
whole map on every rerun, so nothing can animate. Here the map is created
once and kept alive; each rerun only sends a new angle, and the arrow (an SVG
overlay centred on the beach) eases to it with a CSS transition, always along
the shortest way round (350deg -> 10deg turns 20deg, not 340deg).

The basemap is MapLibre GL + CARTO vector tiles (free, no API key), recoloured
at runtime to the app palette (deep navy at night, soft slate by day).
"""

import streamlit as st

_MAPLIBRE = "https://unpkg.com/maplibre-gl@4.7.1/dist"

_HTML = f"""
<link rel="stylesheet" href="{_MAPLIBRE}/maplibre-gl.css">
<div class="wm-root">
  <div class="wm-map"></div>
  <svg class="wm-overlay" viewBox="-100 -100 200 200" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
    <defs>
      <linearGradient id="wm-shaft" x1="0" y1="-90" x2="0" y2="-14" gradientUnits="userSpaceOnUse">
        <stop offset="0" class="wm-stop-tail"/>
        <stop offset="1" class="wm-stop-head"/>
      </linearGradient>
    </defs>
    <g class="wm-compass">
      <circle r="92" class="wm-ring"/>
      <g class="wm-ticks"></g>
      <text x="0" y="-80" class="wm-cardinal wm-north">N</text>
      <text x="81" y="0" class="wm-cardinal">E</text>
      <text x="0" y="81" class="wm-cardinal">S</text>
      <text x="-81" y="0" class="wm-cardinal">W</text>
    </g>
    <g class="wm-arrow">
      <line x1="0" y1="-88" x2="0" y2="-17" class="wm-shaft"/>
      <line x1="0" y1="-88" x2="0" y2="-17" class="wm-flow"/>
      <path d="M -9 -27 L 0 -11 L 9 -27 Z" class="wm-head"/>
    </g>
    <circle r="9" class="wm-pulse"/>
    <circle r="5.2" class="wm-beach"/>
  </svg>
  <div class="wm-loading">טוען מפה…</div>
</div>
"""

_CSS = """
:host { display: block; }
.wm-root {
  position: relative;
  height: 360px;
  border-radius: 12px;
  overflow: hidden;
  background: var(--wm-land);
}
.wm-map { position: absolute; inset: 0; }
.wm-overlay {
  position: absolute; inset: 0; width: 100%; height: 100%;
  pointer-events: none;
}
.wm-loading {
  position: absolute; inset: 0; display: grid; place-items: center;
  font: 500 0.85rem 'Outfit', sans-serif; color: var(--wm-muted);
  transition: opacity 0.4s ease;
}
.wm-root.ready .wm-loading { opacity: 0; pointer-events: none; }

/* Compass: quiet reference, never louder than the arrow. */
.wm-ring { fill: none; stroke: var(--wm-muted); stroke-opacity: 0.22; stroke-width: 0.6; }
.wm-ticks line { stroke: var(--wm-muted); stroke-opacity: 0.35; stroke-width: 0.6; }
.wm-cardinal {
  font: 600 7px 'Outfit', sans-serif; fill: var(--wm-muted); fill-opacity: 0.8;
  text-anchor: middle; dominant-baseline: central;
}
.wm-north { fill: var(--wm-accent); fill-opacity: 1; }

/* The arrow: rotates around the beach (viewBox origin = map centre). */
.wm-arrow {
  transform-origin: 0 0;
  /* ease-out-cubic over 1.1s: the turn itself is visible, then settles. */
  transition: transform 1.1s cubic-bezier(0.33, 1, 0.68, 1);
  filter: var(--wm-glow);
}
.wm-stop-tail { stop-color: var(--wm-accent); stop-opacity: 0; }
.wm-stop-head { stop-color: var(--wm-accent); stop-opacity: 1; }
.wm-shaft { stroke: url(#wm-shaft); stroke-width: 4.2; stroke-linecap: round; }
.wm-flow {
  stroke: var(--wm-flow); stroke-width: 1.6; stroke-linecap: round;
  stroke-dasharray: 3 9;
  animation: wm-flow var(--wm-flow-dur, 1.6s) linear infinite;
}
@keyframes wm-flow { to { stroke-dashoffset: -24; } }
.wm-head { fill: var(--wm-accent); stroke: var(--wm-accent); stroke-width: 1.5; stroke-linejoin: round; }

/* Beach marker: accent dot with a surface ring + a soft pulse. */
.wm-beach { fill: var(--wm-accent); stroke: var(--wm-surface); stroke-width: 2.4; }
.wm-pulse {
  fill: var(--wm-accent); fill-opacity: 0.35;
  transform-origin: 0 0;
  animation: wm-pulse 2.4s cubic-bezier(0.22, 1, 0.36, 1) infinite;
}
@keyframes wm-pulse {
  0% { transform: scale(0.6); opacity: 0.9; }
  100% { transform: scale(2.4); opacity: 0; }
}
@media (prefers-reduced-motion: reduce) {
  .wm-arrow { transition: none; }
  .wm-flow, .wm-pulse { animation: none; }
}

.maplibregl-ctrl-attrib, .maplibregl-ctrl-attrib.maplibregl-compact {
  font: 10px 'Outfit', sans-serif;
  background: var(--wm-surface) !important;
  color: var(--wm-muted) !important;
  opacity: 0.85;
}
.maplibregl-ctrl-attrib a { color: var(--wm-muted) !important; }
.maplibregl-ctrl-attrib-button { filter: var(--wm-attrib-icon, none); }
"""

_JS = """
const MAPLIBRE = "%MAPLIBRE%";
const STYLES = {
  night: "https://basemaps.cartocdn.com/gl/dark-matter-nolabels-gl-style/style.json",
  day: "https://basemaps.cartocdn.com/gl/positron-nolabels-gl-style/style.json",
};

function loadMapLibre() {
  if (window.maplibregl) return Promise.resolve(window.maplibregl);
  if (!window.__wmLoading) {
    window.__wmLoading = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = MAPLIBRE + "/maplibre-gl.js";
      s.onload = () => resolve(window.maplibregl);
      s.onerror = reject;
      document.head.appendChild(s);
    });
  }
  return window.__wmLoading;
}

// Recolour the CARTO basemap to the app palette.
function recolor(map, p) {
  const set = (id, prop, val) => { try { map.setPaintProperty(id, prop, val); } catch (e) {} };
  for (const layer of map.getStyle().layers) {
    const id = layer.id, t = layer.type;
    if (t === "background") set(id, "background-color", p.land);
    else if (/water/.test(id) && t === "fill") set(id, "fill-color", p.water);
    else if (/water/.test(id) && t === "line") set(id, "line-color", p.water);
    else if (/building/.test(id) && t === "fill") { set(id, "fill-color", p.building); set(id, "fill-outline-color", p.building); }
    else if (/(landcover|landuse|park|wood|grass|sand|aeroway)/.test(id) && t === "fill") set(id, "fill-color", p.landAlt);
    else if (/(road|highway|tunnel|bridge|rail|path)/.test(id) && t === "line") {
      const major = /(motorway|trunk|primary|major)/.test(id);
      set(id, "line-color", major ? p.roadMajor : p.road);
    }
    else if (/boundary/.test(id)) { try { map.setLayoutProperty(id, "visibility", "none"); } catch (e) {} }
  }
}

function applyVars(root, d) {
  const v = d.palette;
  root.style.setProperty("--wm-land", v.land);
  root.style.setProperty("--wm-accent", v.accent);
  root.style.setProperty("--wm-flow", v.flow);
  root.style.setProperty("--wm-muted", v.muted);
  root.style.setProperty("--wm-surface", v.surface);
  root.style.setProperty("--wm-glow", v.glow);
  root.style.setProperty("--wm-attrib-icon", d.is_day ? "none" : "invert(1) opacity(0.6)");
  // Stronger wind -> faster flow along the shaft (0.5s .. 2.6s per cycle).
  const kn = Math.max(0, Number(d.speed) || 0);
  root.style.setProperty("--wm-flow-dur", (2.6 - Math.min(kn, 30) / 30 * 2.1).toFixed(2) + "s");
}

function buildTicks(svg) {
  const g = svg.querySelector(".wm-ticks");
  if (g.childElementCount) return;
  for (let a = 0; a < 360; a += 45) {
    if (a % 90 === 0) continue;  // cardinals have letters instead
    const r = Math.PI * a / 180, x = Math.sin(r), y = -Math.cos(r);
    const l = document.createElementNS("http://www.w3.org/2000/svg", "line");
    l.setAttribute("x1", (x * 88).toFixed(2)); l.setAttribute("y1", (y * 88).toFixed(2));
    l.setAttribute("x2", (x * 96).toFixed(2)); l.setAttribute("y2", (y * 96).toFixed(2));
    g.appendChild(l);
  }
}

// Shortest-path rotation: keep a running angle so 350 -> 10 turns +20, not -340.
function rotateTo(arrow, state, target) {
  if (state.angle === undefined) {
    state.angle = target;
  } else {
    const delta = ((target - (state.angle % 360)) % 360 + 540) % 360 - 180;
    state.angle += delta;
  }
  arrow.style.transform = `rotate(${state.angle}deg)`;
}

export default function (component) {
  const { data, parentElement } = component;
  if (!data) return;
  const root = parentElement.querySelector(".wm-root");
  const mapEl = parentElement.querySelector(".wm-map");
  const svg = parentElement.querySelector(".wm-overlay");
  const arrow = parentElement.querySelector(".wm-arrow");
  if (!root || !mapEl || !arrow) return;

  const state = root.__wm || (root.__wm = {});
  applyVars(root, data);
  buildTicks(svg);
  rotateTo(arrow, state, Number(data.angle) || 0);

  const mode = data.is_day ? "day" : "night";
  const center = [data.lon, data.lat];

  loadMapLibre().then((maplibregl) => {
    if (!state.map) {
      state.mode = mode;
      state.map = new maplibregl.Map({
        container: mapEl, style: STYLES[mode], center, zoom: data.zoom,
        interactive: false, attributionControl: { compact: true },
        fadeDuration: 0,
      });
      state.map.on("style.load", () => {
        recolor(state.map, state.palette);
        root.classList.add("ready");
      });
    }
    state.palette = data.palette;
    if (state.mode !== mode) {           // day/night toggle -> swap + recolour
      state.mode = mode;
      state.map.setStyle(STYLES[mode]);
    } else if (state.map.isStyleLoaded()) {
      recolor(state.map, state.palette);
    }
    const c = state.map.getCenter();
    if (Math.abs(c.lng - center[0]) > 1e-6 || Math.abs(c.lat - center[1]) > 1e-6) {
      state.map.easeTo({ center, duration: 900 });  // spot changed -> glide over
    }
  });
}
""".replace("%MAPLIBRE%", _MAPLIBRE)

_COMPONENT = st.components.v2.component(
    "surf_wind_map",
    html=_HTML,
    css=_CSS,
    js=_JS,
)

# Basemap palettes, derived from the app theme tokens (styles.get_theme).
_NIGHT = {
    "land": "#121a33",
    "landAlt": "#141d38",
    "water": "#0a1226",
    "building": "#18223f",
    "road": "rgba(130,145,171,0.11)",
    "roadMajor": "rgba(130,145,171,0.24)",
    "accent": "#DEFF9A",
    "flow": "#0b1021",
    "muted": "#8291ab",
    "surface": "#111830",
    "glow": "drop-shadow(0 0 3px rgba(222,255,154,0.55))",
}
_DAY = {
    "land": "#f8fafc",
    "landAlt": "#f1f5f9",
    "water": "#dce7f0",
    "building": "#eef2f6",
    "road": "rgba(100,116,139,0.18)",
    "roadMajor": "rgba(100,116,139,0.34)",
    "accent": "#3f7d2e",
    "flow": "#ffffff",
    "muted": "#64748b",
    "surface": "#ffffff",
    "glow": "drop-shadow(0 1px 2px rgba(30,41,59,0.25))",
}


def wind_map(lat: float, lon: float, wind_from_deg: float, wind_speed_kn: float,
             is_day: bool, *, key: str = "wind_map", zoom: float = 13.2):
    """Mount the animated wind map. Keep `key` stable so the map persists."""
    return _COMPONENT(
        key=key,
        data={
            "lat": float(lat),
            "lon": float(lon),
            "angle": float(wind_from_deg),
            "speed": float(wind_speed_kn),
            "is_day": bool(is_day),
            "zoom": zoom,
            "palette": _DAY if is_day else _NIGHT,
        },
    )
