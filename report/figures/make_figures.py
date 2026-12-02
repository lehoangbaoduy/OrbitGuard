"""Regenerate the final report's figures (report/orbitguard_final_report.tex) from the repository root:

    uv run --with matplotlib python report/figures/make_figures.py

Inputs: data/TLE_snapshot_53deg_shell.csv, the propagator in orbit_guard/physics, and the final test log
orbitguard_replay_bundle/reference_test_episodes.jsonl (550 episodes, sha256 735694bd...; the bundle is
distributed separately and is not in git). Writes PDFs next to this file. The replay figure (fig_replay.pdf) is
composed from the two app screenshots replay_*.png, not by this script.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from skyfield.keplerlib import propagate as skyfield_propagate

from orbit_guard.physics.constants import J2
from orbit_guard.physics.constants import MU_EARTH_M3_S2 as MU
from orbit_guard.physics.constants import R_EARTH_EQUATORIAL_M as RE
from orbit_guard.physics.dynamics import (
    state_derivative,
    two_body_state_derivative,
)
from orbit_guard.physics.frames import coe_to_cartesian
from orbit_guard.physics.integrator import propagate

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TEST_LOG = ROOT / "orbitguard_replay_bundle" / "reference_test_episodes.jsonl"

# Reference categorical palette, slots 1-5 in fixed order (validated: adjacent CVD dE >= 9.1, normal >= 19.6).
# Hatches are the secondary encoding for grayscale print; the exact values are in Tables II-III of the report.
MODELS = [
    ("no_maneuver", "No-Maneuver", "#2a78d6", ""),
    ("rule_based", "Rule-Based", "#eb6834", "...."),
    ("fixed_margin_mappo", "Fixed-Margin MAPPO", "#1baf7a", "////"),
    ("adaptive_mappo", "Adaptive MAPPO", "#eda100", "\\\\\\\\"),
    ("adaptive_mappo_no_shield", "Adaptive, no shield", "#e87ba4", "xxxx"),
]
CONDITIONS = [
    ("normal", "Normal"),
    ("noise_increase", "Noise ×3"),
    ("density_increase", "Density"),
    ("simultaneous_conjunctions", "Simultaneous"),
    ("capability_reduction", "Capability"),
]
SINGLE = "#2a78d6"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "hatch.linewidth": 0.6, "hatch.color": "white",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def _panel_label(ax, text: str) -> None:
    ax.set_title(text, loc="left", color=INK)


def fig_tle_shell() -> None:
    d = pd.read_csv(ROOT / "data" / "TLE_snapshot_53deg_shell.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), constrained_layout=True)
    ax = axes[0]
    median = d["altitude_km"].median()
    ax.hist(d["altitude_km"], bins=np.arange(460.0, 465.5, 0.1), color=SINGLE, edgecolor="white", linewidth=0.4)
    ax.axvline(median, color=INK, linewidth=1, linestyle="--")
    ax.text(median + 0.15, ax.get_ylim()[1] * 0.9, f"median {median:.1f} km", color=INK, fontsize=7)
    ax.set_xlabel("Altitude (km)"); ax.set_ylabel("Satellites"); _panel_label(ax, "(a) Altitude")
    ax = axes[1]
    ax.hist(d["inclination_deg"], bins=np.arange(53.03, 53.18, 0.0025), color=SINGLE, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Inclination (deg)"); ax.set_ylabel("Satellites"); _panel_label(ax, "(b) Inclination")
    ax.set_xticks([53.04, 53.08, 53.12, 53.16])
    ax = axes[2]
    ax.scatter(d["raan_deg"], d["mean_anomaly_deg"], s=1.5, color=SINGLE, linewidths=0, alpha=0.6, rasterized=True)
    ax.set_xlim(0, 360); ax.set_ylim(0, 360); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_yticks([0, 90, 180, 270, 360])
    ax.set_xlabel("RAAN $\\Omega$ (deg)"); ax.set_ylabel("Mean anomaly $M$ (deg)"); _panel_label(ax, "(c) Phase at snapshot epoch")
    fig.savefig(OUT / "fig_tle_shell.pdf", dpi=300)
    plt.close(fig)


def fig_physics_validation() -> None:
    a, e, inc = 6_840_900.0, 0.00013, np.radians(53.159)
    r0, v0 = coe_to_cartesian(a, e, inc, np.radians(45.0), 0.0, 0.0)
    s0 = np.concatenate([r0, v0])
    dt, horizon = 10.0, 21_600.0
    n = int(horizon / dt)

    # (a) RK4 two-body vs Skyfield, sampled every 10 min over the 6 h horizon.
    two_body = propagate(s0, dt, n, two_body_state_derivative)
    t_check = np.arange(600.0, horizon + 1, 600.0)
    err = [np.linalg.norm(two_body[int(t / dt), :3] - skyfield_propagate(r0, v0, 0.0, np.array(t), MU)[0]) for t in t_check]
    # (b) relative specific-energy drift over the same run.
    energy = np.linalg.norm(two_body[:, 3:], axis=1) ** 2 / 2 - MU / np.linalg.norm(two_body[:, :3], axis=1)
    drift = np.abs(energy / energy[0] - 1.0)
    # (c) J2 nodal regression over 5 days (sampled every 3 h) vs the analytic secular rate.
    days = 5
    full = propagate(s0, dt, int(days * 86_400 / dt), state_derivative)[:: int(3 * 3600 / dt)]
    h = np.cross(full[:, :3], full[:, 3:])
    raan = np.degrees(np.unwrap(np.arctan2(h[:, 0], -h[:, 1])))
    t_days = np.arange(len(raan)) * 3 / 24
    rate = np.degrees(-1.5 * J2 * (RE / (a * (1 - e * e))) ** 2 * np.sqrt(MU / a**3) * np.cos(inc)) * 86_400
    observed = np.polyfit(t_days, raan, 1)[0]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), constrained_layout=True)
    ax = axes[0]
    ax.plot(t_check / 3600, np.array(err) * 100, color=SINGLE, linewidth=2)
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Position error (cm)"); ax.set_ylim(bottom=0)
    _panel_label(ax, "(a) RK4 vs. Skyfield, two-body")
    ax = axes[1]
    t_h = np.arange(len(drift)) * dt / 3600
    ax.semilogy(t_h[1:], drift[1:], color=SINGLE, linewidth=1)
    ax.set_xlabel("Time (h)"); ax.set_ylabel("$|\\mathcal{E}/\\mathcal{E}_0 - 1|$")
    _panel_label(ax, "(b) Energy drift, two-body")
    ax = axes[2]
    ax.plot(t_days, raan[0] + rate * t_days, color=INK, linewidth=1, linestyle="--", label=f"analytic ({rate:.2f}°/day)")
    every = slice(None, None, 2)  # one marker per 6 h, hollow, so the analytic line stays visible underneath
    ax.plot(t_days[every], raan[every], linestyle="none", marker="o", markersize=4, markerfacecolor="white",
            markeredgecolor=SINGLE, markeredgewidth=1.2, label=f"simulated ({observed:.2f}°/day)")
    ax.set_xlabel("Time (days)"); ax.set_ylabel("RAAN $\\Omega$ (deg)")
    ax.legend(frameon=False, loc="upper right")
    _panel_label(ax, "(c) $J_2$ nodal regression")
    fig.savefig(OUT / "fig_physics_validation.pdf")
    plt.close(fig)


def _load_test_log() -> list[dict]:
    with TEST_LOG.open() as handle:
        return [json.loads(line) for line in handle]


def _grouped_bars(values: dict, ylabel: str, filename: str, ylim: tuple[float, float] | None, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.3), constrained_layout=True)
    width = 0.16
    x = np.arange(len(CONDITIONS))
    for index, (key, label, color, hatch) in enumerate(MODELS):
        heights = [values[(key, condition)] for condition, _ in CONDITIONS]
        positions = x + (index - 2) * width
        ax.bar(positions, heights, width=width * 0.9, color=color, hatch=hatch, edgecolor="white", linewidth=0.4, label=label)
        for position, height in zip(positions, heights):
            if height == 0:  # a zero bar is invisible; mark it instead of leaving an unexplained gap
                ax.text(position, 0, "0", ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.set_xticks(x, [name for _, name in CONDITIONS])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter(fmt))
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1.6)
    fig.savefig(OUT / filename)
    plt.close(fig)


def fig_results(records: list[dict]) -> None:
    unsafe, fuel = collections.defaultdict(list), collections.defaultdict(list)
    for record in records:
        key = (record["model_name"], record["shift_type"])
        unsafe[key].append(record["collision_count"] > 0 or record["unsafe_conjunction_count"] > 0)
        fuel[key].append(record["total_delta_v_mps"])
    _grouped_bars({k: float(np.mean(v)) for k, v in unsafe.items()}, "Collision-or-unsafe rate", "fig_results_unsafe.pdf", (0, 1.05), "%.1f")
    _grouped_bars({k: float(np.mean(v)) for k, v in fuel.items()}, "Fleet $\\Delta v$ per episode (m/s)", "fig_results_dv.pdf", None, "%.0f")


def main() -> None:
    records = _load_test_log()
    assert len(records) == 550 and all(r["status"] == "ok" for r in records)
    fig_tle_shell()
    fig_physics_validation()
    fig_results(records)
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.pdf")))


if __name__ == "__main__":
    main()
