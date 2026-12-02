"""Static shell of the replay app (redesign PR2): header, tab bar, shield control, summary strip, stage regions.

Server-rendered from the episode index, the selection and (optionally) the payload of the selected episode. There is
deliberately no `dcc.Graph`: every chart is drawn by the vendored plotly.js in the JS stage (decision D1), and the
regions below (`og-scene`, `og-playback`, `og-timeline`, `og-rail-right`) are the mount points those modules fill.
Missing combinations are disabled with the reason "no trace recorded" (real-data rule 4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from dash import dcc, html

from orbit_guard.visualization.episodes import EpisodeIndex
from orbit_guard.visualization.layout_playback import playback_bar
from orbit_guard.visualization.layout_strip import DASH, NO_TRACE, summary_strip
from orbit_guard.visualization.selection import Selection, resolve_selection
from orbit_guard.visualization.vocabulary import (
    CAPABILITY_VOCAB,
    EVENT_VOCAB,
    PAIR_VOCAB,
    SAT_VOCAB,
)

__all__ = ["build_layout", "control_states", "fuel_alert_bar", "meta_children", "policy_label", "shield_off_bar", "summary_strip"]

SHIELD_OFF_TEXT = "SHIELD OFF — nothing overrides the policy"
SHIELD_OFF_NOTE = "Every proposed action is applied as-is. Remaining events: ■ maneuver · ◆ high risk · ○ inside d_safe · ✕ collision."
# The tabs tell one story: no collision avoidance at all, the policy network before training, and after training.
_POLICY_NAMES = {"no_maneuver": "NO AVOIDANCE", "untrained": "UNTRAINED AI", "trained": "TRAINED AI"}
_SHIELD_GLYPHS = {"on": "◇", "off": "⊘"}
_PANES = (("og-fuel", "Fleet fuel"), ("og-risk", "Conjunction & risk"))


def policy_label(policy: str) -> str:
    return _POLICY_NAMES.get(policy, policy.replace("_", " ").upper())


NO_TRACE_SHORT = "no trace"


def _state(*, pressed: bool, disabled: bool, class_name: str) -> dict[str, Any]:
    """The props of a segmented-control button that change with the selection (also the callback outputs).

    An unavailable option is `aria-disabled`, not natively disabled: it stays in the tab order and keeps its tooltip,
    so keyboard and screen-reader users can reach it and learn why it does nothing.
    """
    return {
        "className": class_name + (" is-active" if pressed else "") + (" is-disabled" if disabled else ""),
        "aria-disabled": disabled,
        "title": NO_TRACE if disabled else None,
        "aria-pressed": pressed,
    }


def _segment(kind: str, key: str, text: Any, state: Mapping[str, Any]) -> html.Button:
    return html.Button(text, id={"type": kind, "id": key}, n_clicks=0, **state)


def _recorded(index: EpisodeIndex, selection: Selection, *, policy: str | None = None, shield: bool | None = None) -> bool:
    if selection.scenario_id is None:
        return False
    found = index.find(selection.scenario_id, selection.policy if policy is None else policy, selection.shield if shield is None else shield)
    return found is not None


def _opens(index: EpisodeIndex, selection: Selection, policy: str) -> bool | None:
    """The shield setting a click on `policy` opens (the same rule as the click, `resolve_selection`); None if neither."""
    if selection.scenario_id is None:
        return None
    if policy == selection.policy:
        return selection.shield if _recorded(index, selection) else None
    target = resolve_selection(index, selection, policy=policy)
    return target.shield if target.policy == policy else None


def _policy_text(policy: str, shield: bool, recorded: bool) -> list[html.Span]:
    spans = [html.Span(policy_label(policy), className="og-tab-name"), html.Span(f"{policy} policy · shield {'ON' if shield else 'OFF'}", className="og-tab-sub")]
    return spans if recorded else [*spans, html.Span(NO_TRACE, className="og-tab-reason")]


def _shield_text(key: str, recorded: bool) -> list[Any]:
    spans: list[Any] = [html.Span(_SHIELD_GLYPHS[key], className=f"og-glyph og-glyph-{key}"), key.upper()]
    return spans if recorded else [*spans, html.Span(NO_TRACE_SHORT, className="og-seg-reason")]


def control_states(index: EpisodeIndex, selection: Selection) -> dict[str, dict[str, dict[str, Any]]]:
    """Per control kind and id, the props that depend on the selection; layout and callbacks share this one source."""
    scenarios = {
        s.scenario_id: _state(pressed=s.scenario_id == selection.scenario_id, disabled=False, class_name="og-seg")
        for s in index.scenarios()
    }
    policies = {
        policy: {
            **_state(pressed=policy == selection.policy, disabled=not (ok := (opens := _opens(index, selection, policy)) is not None), class_name="og-tab"),
            "children": _policy_text(policy, selection.shield if opens is None else opens, ok),
        }
        for policy in index.policies()
    }
    shields = {
        key: {
            **_state(pressed=selection.shield == value, disabled=not (ok := _recorded(index, selection, shield=value)), class_name="og-seg"),
            "children": _shield_text(key, ok),
        }
        for key, value in (("on", True), ("off", False))
    }
    return {"og-scenario": scenarios, "og-policy": policies, "og-shield": shields}


def _scenario_group(index: EpisodeIndex, states: Mapping[str, Mapping[str, Any]]) -> html.Div:
    buttons = [
        _segment("og-scenario", s.scenario_id, [html.Span(s.label, className="og-seg-label"), html.Span(f"seed {s.seed}", className="og-seg-sub")], states[s.scenario_id])
        for s in index.scenarios()
    ]
    return html.Div(
        [html.Span("SCENARIO", className="og-kicker"), html.Div(buttons, className="og-segmented", role="group", **{"aria-label": "Scenario"})],
        className="og-scenarios",
    )


def meta_children(index: EpisodeIndex, selection: Selection, payload: Mapping[str, Any] | None) -> list[html.Span]:
    """Model, condition, seed, size and the recorded outcome of the selected episode ("—" when none is loaded)."""
    entry = None if selection.scenario_id is None else index.find(selection.scenario_id, selection.policy, selection.shield)
    if entry is None:
        return [html.Span(DASH)]
    meta = entry.meta
    size = f"{meta.n_agents} sats" + ("" if payload is None else f" · {payload['dims']['steps']} × {payload['dims']['control_dt_s']:g} s")
    children = [html.Span(meta.model), html.Span(meta.condition), html.Span(f"seed {meta.seed} · {size}")]
    if payload is not None:
        collided = payload["summary"]["collisions"] > 0
        glyph, text = ("✕", "COLLISION") if collided else ("●", "NO COLLISION")
        children.append(html.Span(f"{glyph} {text}", className="og-outcome" + (" is-collision" if collided else "")))
    return children


def _header(index: EpisodeIndex, selection: Selection, payload: Mapping[str, Any] | None, states: Mapping[str, Any]) -> html.Header:
    return html.Header(
        [
            html.Div([html.H1("ORBITGUARD", className="og-wordmark"), html.Span("EPISODE REPLAY", className="og-kicker")], className="og-brand"),
            _scenario_group(index, states["og-scenario"]),
            html.Div(meta_children(index, selection, payload), id="og-meta-line", className="og-meta-line"),
        ],
        className="og-header",
    )


def _policy_tabs(states: Mapping[str, Mapping[str, Any]]) -> html.Div:
    tabs = [_segment("og-policy", policy, state["children"], {k: v for k, v in state.items() if k != "children"}) for policy, state in states.items()]
    return html.Div(tabs, className="og-tabs", role="group", **{"aria-label": "Policy"})


def _shield_control(states: Mapping[str, Mapping[str, Any]]) -> html.Div:
    buttons = [_segment("og-shield", key, states[key]["children"], {k: v for k, v in states[key].items() if k != "children"}) for key in _SHIELD_GLYPHS]
    return html.Div(
        [html.Span("SHIELD", className="og-kicker"), html.Div(buttons, className="og-segmented", role="group", **{"aria-label": "Shield"})],
        className="og-shield-control",
    )


def shield_off_bar(selection: Selection) -> html.Div | None:
    if selection.shield or selection.scenario_id is None:
        return None
    return html.Div(
        [html.Span(SHIELD_OFF_TEXT, className="og-shield-off-text"), html.Span(SHIELD_OFF_NOTE, id="og-shield-off-events", className="og-shield-off-events")],
        id="og-shield-off-bar",
        className="og-shield-off-bar",
    )


_EMPTY_LEFT_MPS = 1e-9  # the callout itself appears from `fuel.half_spent_step` (derived/fuel.HALF_SPENT_FRACTION)


def _clock(step: int, control_dt_s: float) -> str:
    """T+hh:mm:ss, the same reading as the stage clock (assets/14 `clockText`)."""
    seconds = round(step * control_dt_s)
    return f"T+{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def _spent_percent(left: float, budget: float) -> str:
    if left <= _EMPTY_LEFT_MPS:
        return "100%"
    percent = (1.0 - left / budget) * 100.0
    return ">99%" if percent >= 99.5 else f"{percent:.0f}%"


def fuel_alert_bar(payload: Mapping[str, Any] | None) -> html.Div | None:
    """Callout when the recorded episode spent half or more of the fleet's usable fuel; None otherwise.

    Every number comes from the trace (`fuel`, `dims`): how much was spent, when half was gone, and either when every
    working thruster ran dry (and how long before the end) or how much was left at the end.
    """
    fuel = (payload or {}).get("fuel") or {}
    dims = (payload or {}).get("dims") or {}
    half, budget, totals = fuel.get("half_spent_step"), fuel.get("total_budget_mps"), fuel.get("total_mps")
    steps, control_dt_s = dims.get("steps"), dims.get("control_dt_s")
    if half is None or not budget or not totals or steps is None or not control_dt_s:
        return None
    left = totals[-1]
    if left is None:
        return None
    noun = "USABLE FUEL" if (fuel.get("stranded_mps") or 0) > 0 else "FUEL"
    title = f"{_spent_percent(left, budget)} OF THE FLEET'S {noun} SPENT"
    detail = f"Half of it was gone by {_clock(half, control_dt_s)}"
    empty = fuel.get("all_empty_step")
    if empty is not None and empty < steps:
        detail += (f"; every working thruster was empty from {_clock(empty, control_dt_s)}, "
                   f"{_duration((steps - empty) * control_dt_s)} before the end")
    elif empty is None:
        left_text = "<0.01" if 0 < left < 0.005 else f"{left:.2f}"  # a non-zero remainder never prints as 0.00
        detail += f"; {left_text} of {budget:.2f} m/s was left at the end"
    return html.Div(
        [html.Span(title, className="og-fuel-alert-text"), html.Span(detail + ".", id="og-fuel-alert-detail", className="og-fuel-alert-detail")],
        id="og-fuel-alert-bar",
        className="og-fuel-alert-bar",
    )


def _pane(pane_id: str, title: str) -> html.Section:
    return html.Section([html.H2(title, className="og-kicker og-pane-title"), html.Div(id=f"{pane_id}-body", className="og-pane-body")], id=pane_id, className="og-pane")


def _empty_state() -> html.Div:
    return html.Div(
        [html.Div("No episode loaded", className="og-empty-title"), html.Div("Record traces with scripts/record_replay_traces.py, then point the app at that directory.", className="og-empty-hint")],
        id="og-empty",
        className="og-empty",
        role="status",
    )


def _loading(selection: Selection) -> html.Div:
    """Overlay shown until the stage has drawn; the stage fills the detail line so it can never describe another episode."""
    return html.Div(
        [html.Span(className="og-loading-rule"), html.Span("LOADING TRACE", className="og-loading-title"), html.Span(id="og-loading-detail", className="og-loading-detail")],
        id="og-loading",
        className="og-loading",
        role="status",
        hidden=selection.scenario_id is None,
    )


SCALE_CAPTION = (
    "Satellite models are enlarged for visibility, not drawn to scale, and the light direction is fixed: visual aids, not data. "
    "A collided satellite is shown stopped at its impact point (in the simulation the debris keeps orbiting)."
)


_DASH_CLASS = {"dot": "is-dot", "dash": "is-dash", "solid": "is-solid"}


def _legend() -> html.Div:
    """Three rows from the single vocabulary: satellite and event chips, pair-line samples, capability marks (PRD §41)."""
    def chip(style, tag: str, sample: html.Span | None = None) -> html.Span:
        mark = sample if sample is not None else html.Span(style.glyph, className="og-legend-glyph", style={"--chip": style.color})
        return html.Span([mark, html.Span(style.label, className="og-legend-label"), html.Span(className="og-legend-off")], className="og-legend-chip", **{"data-legend": tag})

    sat_row = [chip(style, style.name) for style in (*SAT_VOCAB[1:], *EVENT_VOCAB[1:3])]
    pair_row = [chip(style, f"pair-{style.name}", html.Span(className=f"og-legend-line {_DASH_CLASS[style.dash]}", style={"--chip": style.color})) for style in PAIR_VOCAB[1:3]]
    pair_row = [html.Span("PAIR LINE", className="og-legend-kicker"), *pair_row]
    capability_row = [html.Span([html.Span(style.glyph, className="og-legend-glyph"), html.Span(style.label, className="og-legend-label")], className="og-legend-chip is-capability", **{"data-legend": f"capability-{key}"}) for key, style in CAPABILITY_VOCAB.items()]
    rows = [html.Div(row, className="og-legend-chips") for row in (sat_row, pair_row, capability_row)]
    return html.Div([*rows, html.Div(SCALE_CAPTION, className="og-legend-caption")], id="og-legend", className="og-legend")


def _stage_controls() -> html.Div:
    """Zoom, orbit-ring toggle and camera reset; the browser stage wires them (assets/19)."""
    def button(button_id: str, text: str, label: str, **extra: Any) -> html.Button:
        # symbol buttons need a spoken name; words are their own name (label in name, WCAG 2.5.3)
        spoken = {"aria-label": label} if len(text) == 1 else {}
        return html.Button(text, id=button_id, className="og-stage-btn", type="button", title=label, **spoken, **extra)

    return html.Div(
        [button("og-zoom-out", "−", "Zoom out"), button("og-zoom-in", "+", "Zoom in"), button("og-orbits", "Orbits", "Show or hide the orbit rings", **{"aria-pressed": True}), button("og-view-reset", "View", "Reset the camera")],
        className="og-stage-controls",
    )


def _stage(selection: Selection) -> html.Section:
    return html.Section(
        [
            html.Div([html.Div(id="og-stars-far", className="og-stars og-stars-far"), html.Div(id="og-stars-near", className="og-stars og-stars-near")], className="og-starfield", **{"aria-hidden": "true"}),
            html.Div(id="og-scene", className="og-scene", role="group", tabIndex=0, **{"aria-label": "3D constellation view", "aria-roledescription": "3D view; arrow keys rotate, plus and minus zoom"}),
            *(html.Span(className=f"og-corner og-corner-{corner}", **{"aria-hidden": "true"}) for corner in ("tl", "tr", "bl", "br")),
            _loading(selection),
            html.Div(id="og-clock", className="og-clock"),
            html.Div(id="og-banner", className="og-banner", **{"aria-hidden": "true"}),
            _legend(),
            _stage_controls(),
            html.Div([_pane("og-tracked", "Tracked this step"), _pane("og-inspector", "Inspector")], id="og-dock", className="og-dock"),
        ],
        id="og-stage",
        className="og-stage",
    )


PHONE_TABS = (("risk", "Risk"), ("timeline", "Timeline"), ("inspect", "Inspect"))
DEFAULT_PHONE_TAB = "risk"


def _phone_tabs() -> html.Div:
    """Risk / Timeline / Inspect switcher; only shown below 760 px (CSS), where the panes become one tab at a time."""
    buttons = [
        html.Button(label, id=f"og-phone-tab-{key}", className="og-seg og-phone-tab" + (" is-active" if key == DEFAULT_PHONE_TAB else ""), type="button", **{"aria-pressed": key == DEFAULT_PHONE_TAB, "data-tab": key})
        for key, label in PHONE_TABS
    ]
    return html.Div(buttons, className="og-segmented og-phone-tabs", role="group", **{"aria-label": "Panels"})


def _main(selection: Selection, payload: Mapping[str, Any] | None) -> html.Main:
    return html.Main(
        [
            html.Div(
                [
                    _stage(selection),
                    playback_bar(payload),
                    _phone_tabs(),
                    html.Div(id="og-phone-inspect", className="og-phone-inspect"),
                    html.Section([html.H2("Timeline", className="og-kicker og-pane-title"), html.Div(id="og-timeline-body")], id="og-timeline", className="og-pane og-timeline"),
                ],
                className="og-col-main",
            ),
            html.Aside([_pane(pane_id, title) for pane_id, title in _PANES], id="og-rail-right", className="og-rail", **{"aria-label": "Fleet fuel and conjunction risk"}),
        ],
        className="og-main",
    )


def build_layout(index: EpisodeIndex, selection: Selection, payload: Mapping[str, Any] | None = None) -> html.Div:
    empty = selection.scenario_id is None
    states = control_states(index, selection)
    return html.Div(
        [
            html.A("Skip to playback controls", href="#og-playback", className="og-skip"),
            html.Div(id="og-live", className="og-sr-only", role="status", **{"aria-live": "polite"}),
            html.Div(id="og-alert", className="og-sr-only", role="alert"),
            dcc.Store(id="og-payload", data=payload),
            dcc.Store(id="og-selection", data=asdict(selection)),
            _header(index, selection, payload, states),
            html.Div(
                [
                    html.Div([_policy_tabs(states["og-policy"]), _shield_control(states["og-shield"])], className="og-tabbar-row"),
                    html.Div(shield_off_bar(selection), id="og-shield-off-slot", role="status"),
                    html.Div(fuel_alert_bar(payload), id="og-fuel-alert-slot", role="status"),
                ],
                id="og-tabbar",
                className="og-tabbar",
            ),
            summary_strip(payload),
            _empty_state() if empty else html.Div(id="og-empty-slot"),
            _main(selection, payload),
        ],
        id="og-app",
        className="og-app is-empty" if empty else "og-app",
        **{"data-phone-tab": DEFAULT_PHONE_TAB},
    )
