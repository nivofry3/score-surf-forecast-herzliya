"""
hour_slider_component.py
========================
A modern hour slider for the wind map (replaces st.select_slider there).

Why a custom component: Streamlit's built-in slider places its thumb with
react-aria, which flips to right-to-left when the browser language is Hebrew,
while Streamlit still draws the filled track and the min/max labels
left-to-right -- so on Hebrew phones and browsers the thumb sat at the mirrored
spot (07:00 shown at ~70% of the track). This slider is a native
<input type="range"> forced to LTR, so the thumb, the fill and the labels
always line up, in every language.

Look: thin rounded track with a neon-lime fill, glowing thumb, a floating
hour bubble that follows the thumb while dragging, and hour ticks below.
Python only reruns when the finger is released.
"""

import streamlit as st

_HTML = """
<div class="hs-root" dir="ltr">
  <div class="hs-bubble"></div>
  <input class="hs-input" type="range" min="0" max="0" step="1" value="0" aria-label="שעה">
  <div class="hs-ticks"></div>
</div>
"""

_CSS = """
:host { display: block; }
.hs-root {
  --accent: #DEFF9A;
  --accent-glow: rgba(222, 255, 154, 0.55);
  --track: rgba(130, 145, 171, 0.22);
  --muted: #8291ab;
  --ink: #0d1633;
  --thumb: 22px;
  --pct: 0;
  /* thumb centre / fill end, corrected for the thumb's own width */
  --pos: calc(var(--thumb) / 2 + (100% - var(--thumb)) * var(--pct) / 100);
  position: relative;
  direction: ltr;
  padding: 34px 2px 4px;
  margin-top: 12px;          /* room between the card subtitle and the bubble */
  user-select: none;
  -webkit-user-select: none;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
}

/* ---- floating hour bubble ---- */
.hs-bubble {
  position: absolute;
  top: 0;
  left: var(--pos);
  transform: translateX(-50%);
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--accent);
  color: var(--ink);
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  white-space: nowrap;
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
  pointer-events: none;
  transition: transform 0.15s ease;
}
.hs-bubble::after {
  content: "";
  position: absolute;
  left: 50%;
  bottom: -4px;
  width: 8px;
  height: 8px;
  background: var(--accent);
  transform: translateX(-50%) rotate(45deg);
  border-radius: 1px;
}
.hs-root.hs-dragging .hs-bubble { transform: translateX(-50%) scale(1.08); }

/* ---- range input ---- */
.hs-input {
  -webkit-appearance: none;
  appearance: none;
  display: block;
  width: 100%;
  height: 28px;               /* comfortable touch target */
  margin: 0;
  background: transparent;
  cursor: pointer;
  touch-action: pan-y;        /* vertical swipes still scroll the page */
  -webkit-tap-highlight-color: transparent;
}
.hs-input:focus { outline: none; }

.hs-input::-webkit-slider-runnable-track {
  height: 6px;
  border-radius: 999px;
  background: linear-gradient(to right, var(--accent) 0 var(--pos), var(--track) var(--pos) 100%);
}
.hs-input::-moz-range-track {
  height: 6px;
  border-radius: 999px;
  background: linear-gradient(to right, var(--accent) 0 var(--pos), var(--track) var(--pos) 100%);
}

.hs-input::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: var(--thumb);
  height: var(--thumb);
  margin-top: calc((6px - var(--thumb)) / 2);
  border-radius: 50%;
  background: var(--accent);
  border: 4px solid var(--ink);
  box-shadow: 0 0 0 2px var(--accent), 0 0 16px var(--accent-glow);
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.hs-input::-moz-range-thumb {
  width: var(--thumb);
  height: var(--thumb);
  box-sizing: border-box;
  border-radius: 50%;
  background: var(--accent);
  border: 4px solid var(--ink);
  box-shadow: 0 0 0 2px var(--accent), 0 0 16px var(--accent-glow);
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.hs-root.hs-dragging .hs-input::-webkit-slider-thumb,
.hs-input:focus-visible::-webkit-slider-thumb {
  transform: scale(1.15);
  box-shadow: 0 0 0 2px var(--accent), 0 0 22px var(--accent-glow);
}
.hs-root.hs-dragging .hs-input::-moz-range-thumb,
.hs-input:focus-visible::-moz-range-thumb {
  transform: scale(1.15);
}

/* ---- hour ticks ---- */
.hs-ticks {
  position: relative;
  height: 18px;
  margin-top: 4px;
}
.hs-tick {
  position: absolute;
  top: 0;
  transform: translateX(-50%);
  font-size: 0.7rem;
  color: var(--muted);
  white-space: nowrap;
}
.hs-tick::before {           /* tiny notch above each label */
  content: "";
  position: absolute;
  left: 50%;
  top: -5px;
  width: 1px;
  height: 4px;
  background: var(--track);
}
.hs-tick.hs-first { transform: none; }
.hs-tick.hs-first::before { left: 10px; }
.hs-tick.hs-last { transform: translateX(-100%); }
.hs-tick.hs-last::before { left: auto; right: 10px; }
.hs-tick.hs-on { color: var(--accent); }

@media (prefers-reduced-motion: reduce) {
  .hs-bubble, .hs-input::-webkit-slider-thumb, .hs-input::-moz-range-thumb { transition: none; }
}
"""

_JS = """
export default function (component) {
  const { data, parentElement, setStateValue } = component
  const root = parentElement.querySelector(".hs-root")
  if (!root) return
  const input = root.querySelector(".hs-input")
  const bubble = root.querySelector(".hs-bubble")
  const ticksEl = root.querySelector(".hs-ticks")

  const labels = (data && data.labels) || []
  const n = labels.length
  const last = Math.max(0, n - 1)
  const pctOf = (i) => (last ? (i / last) * 100 : 0)

  // Ticks: first, last, and every 6th hour in between (00, 06, 12, 18 ...).
  const sig = labels.join(",")
  if (root._sig !== sig) {
    root._sig = sig
    ticksEl.innerHTML = ""
    labels.forEach((label, i) => {
      const hour = parseInt(label, 10)
      const edge = i === 0 || i === last
      if (!edge && hour % 6 !== 0) return
      if (!edge && (i < 2 || i > last - 2)) return   // keep room around the ends
      const t = document.createElement("span")
      t.className = "hs-tick" + (i === 0 ? " hs-first" : "") + (i === last ? " hs-last" : "")
      t.dataset.i = String(i)
      // same thumb-width correction as the fill, so ticks sit under the thumb
      t.style.left = `calc(11px + (100% - 22px) * ${pctOf(i)} / 100)`
      t.textContent = label
      ticksEl.appendChild(t)
    })
  }

  input.min = "0"
  input.max = String(last)

  const paint = (i) => {
    root.style.setProperty("--pct", String(pctOf(i)))
    bubble.textContent = labels[i] || ""
    ticksEl.querySelectorAll(".hs-tick").forEach((t) => t.classList.toggle("hs-on", Number(t.dataset.i) === i))
  }

  if (!root._dragging) {
    const idx = Math.min(last, Math.max(0, Number(data && data.index) || 0))
    input.value = String(idx)
    paint(idx)
  }

  const onInput = () => { root._dragging = true; root.classList.add("hs-dragging"); paint(Number(input.value)) }
  const onChange = () => {
    root._dragging = false
    root.classList.remove("hs-dragging")
    const i = Number(input.value)
    paint(i)
    setStateValue("index", i)          // Python reruns only on release
  }
  const onEnd = () => { if (root._dragging) onChange() }

  input.addEventListener("input", onInput)
  input.addEventListener("change", onChange)
  input.addEventListener("pointerup", onEnd)
  input.addEventListener("touchend", onEnd)
  return () => {
    input.removeEventListener("input", onInput)
    input.removeEventListener("change", onChange)
    input.removeEventListener("pointerup", onEnd)
    input.removeEventListener("touchend", onEnd)
  }
}
"""

_COMPONENT = st.components.v2.component(
    "surf_hour_slider",
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def _stored_index(key: str):
    """Last index the user picked for this slider (None if never moved)."""
    stored = st.session_state.get(key)
    if stored is None:
        return None
    value = getattr(stored, "index", None)
    if value is None and isinstance(stored, dict):
        value = stored.get("index")
    return value


def hour_slider(labels: list, value: str, *, key: str) -> str:
    """
    Show the slider and return the selected label (e.g. "09:00").
    `value` is the starting hour; after the user moves the slider, their
    choice is kept for as long as `key` stays the same.
    """
    labels = list(labels)
    if not labels:
        return value
    default_idx = labels.index(value) if value in labels else 0
    idx = _stored_index(key)
    idx = default_idx if idx is None else int(idx)
    idx = max(0, min(len(labels) - 1, idx))

    result = _COMPONENT(
        key=key,
        data={"labels": labels, "index": idx},
        default={"index": idx},
        on_index_change=lambda: None,
    )
    picked = getattr(result, "index", None) if result is not None else None
    if picked is None:
        picked = idx
    return labels[max(0, min(len(labels) - 1, int(picked)))]
