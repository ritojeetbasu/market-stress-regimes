"""Figures for the README and report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .evaluate import REGIMES
from .index import COMPONENTS

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
REGIME_COLORS = ("#84b9f3", "#257de0", "#0e3d7e")  # one hue, light to dark: ordered states

EVENTS = {
    "2008-09-15": "Lehman",
    "2011-08-05": "US downgrade",
    "2015-08-24": "China sell-off",
    "2020-03-16": "Covid",
    "2022-06-13": "Fed hikes",
}

STYLE = {
    "figure.facecolor": "white",
    "savefig.dpi": 160,
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "legend.frameon": False,
}


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def stress_and_regimes(stress: pd.Series, probs: pd.DataFrame, path: Path) -> None:
    stress = stress.reindex(probs.index)
    state = probs.to_numpy().argmax(axis=1)
    fig, (top, strip) = plt.subplots(
        2, 1, figsize=(10, 4.6), sharex=True, height_ratios=[8, 1], gridspec_kw={"hspace": 0.08}
    )
    top.plot(stress.index, stress, color=INK, lw=0.9)
    top.set(ylim=(0, 118), yticks=range(0, 101, 25), ylabel="Index (0–100)")
    top.grid(axis="y")
    top.set_title("Stress index, with out-of-sample regime calls below")
    for day, name in EVENTS.items():
        when = pd.Timestamp(day)
        top.axvline(when, ymax=100 / 118, color=MUTED, lw=0.7, ls=":")
        top.text(when, 103, name, ha="center", color=MUTED, fontsize=9)
    for k, color in enumerate(REGIME_COLORS):
        strip.fill_between(stress.index, 0, 1, where=state == k, color=color, step="post", lw=0)
    strip.set(yticks=[], ylim=(0, 1), xlim=(stress.index[0], stress.index[-1]))
    strip.legend(
        handles=[Patch(color=c, label=n) for c, n in zip(REGIME_COLORS, REGIMES)],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.6),
        ncols=3,
    )
    _save(fig, path)


def components(ranks: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"hspace": 0.5})
    for ax, (key, name) in zip(axes, COMPONENTS.items()):
        ax.fill_between(ranks.index, 0, ranks[key], color=BLUE, alpha=0.2, lw=0)
        ax.plot(ranks.index, ranks[key], color=BLUE, lw=0.7)
        ax.set(ylim=(0, 100), yticks=[0, 50, 100])
        ax.set_title(name, fontsize=10)
        ax.grid(axis="y")
    axes[-1].set_xlim(ranks.dropna(how="all").index[0], ranks.index[-1])
    fig.supylabel("Percentile of own history", fontsize=10, color=MUTED, x=0.06)
    _save(fig, path)


def against_ofr(stress: pd.Series, ofr: pd.Series, path: Path) -> None:
    both = pd.concat([stress, ofr], axis=1).dropna().rank(pct=True) * 100
    both = both.rolling(21).mean()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for column, color, name in zip(
        both, (BLUE, ORANGE), ("This index", "OFR Financial Stress Index")
    ):
        ax.plot(both.index, both[column], color=color, lw=1.4, label=name)
    ax.set(ylim=(0, 100), ylabel="Full-sample percentile", xlim=(both.index[0], both.index[-1]))
    ax.set_title("Compared with the official OFR index (21-day averages)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)
    _save(fig, path)


def _bars(ax: plt.Axes, values: pd.Series, fmt: str) -> None:
    """Horizontal bars; models that use the stress index are highlighted."""
    y = np.arange(len(values))[::-1]
    colors = [ORANGE if "stress" in name else BLUE for name in values.index]
    ax.barh(y, values, height=0.6, color=colors)
    ax.set_yticks(y, values.index, color=INK)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    for position, value in zip(y, values):
        ax.text(value + values.max() * 0.015, position, fmt.format(value), va="center")


BAR_LEGEND = [
    Patch(color=BLUE, label="Returns only"),
    Patch(color=ORANGE, label="Uses the stress index"),
]


def forecast_scores(scores: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _bars(ax, scores["qlike"].sort_values(), "{:.3f}")
    ax.set_title("21-day volatility forecasts: QLIKE loss (lower is better)")
    ax.legend(handles=BAR_LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=2)
    _save(fig, path)


def var_breaches(table: pd.DataFrame, level: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    _bars(ax, 100 * table["breach_rate"], "{:.2f}%")
    ax.axvline(100 * level, color=INK, lw=1.2, ls="--")
    ax.text(100 * level, len(table) - 0.45, f"target {level:.0%}", ha="center", color=INK)
    ax.set_title(f"{1 - level:.0%} value at risk: share of days with a larger loss", pad=20)
    ax.legend(handles=BAR_LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=2)
    _save(fig, path)
