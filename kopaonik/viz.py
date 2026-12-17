from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from .data import BASE_NODE, SKILLS, ResortData  # noqa: E402
from .model import Solution  # noqa: E402

PISTE = {"Nursery": "#008a17", "Blue": "#257de0", "Red": "#ec4647",
         "Black": "#191919", "SkiRoad": "#9c9c9c"}
LIFT_COLOR = "#6a4ce2"
# Categorical slots (validated default palette, fixed order).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    "savefig.bbox": "tight",
})


def _edge_list(data: ResortData):
    out = [("L", i, r.from_node, r.to_node, "Lift", r["name"]) for i, r in data.lifts.iterrows()]
    out += [("S", i, r.from_node, r.to_node, r.category, r["name"]) for i, r in data.slopes.iterrows()]
    return out


def draw_network(data: ResortData, ax=None, counts: dict | None = None, title: str = "",
                 closed: tuple = ()):
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 8))
    pos = {n: (r.x, r.elevation_m) for n, r in data.nodes.iterrows()}
    xs, ys = zip(*pos.values())
    ax.set_xlim(min(xs) - 0.6, max(xs) + 1.6)
    ax.set_ylim(min(ys) - 60, max(ys) + 80)
    pair_idx = defaultdict(int)
    max_n = max(counts.values()) if counts else 1
    # one label per (kind, from, to): parallel variants share it, e.g. "Lift 21×6" / "21×2 · 21a×2"
    labels: dict[tuple, dict] = {}
    for kind, eid, a, b, cat, name in _edge_list(data):
        key = tuple(sorted((a, b)))
        k = pair_idx[key]
        pair_idx[key] += 1
        rad = 0.08 + 0.09 * k if a < b else -(0.08 + 0.09 * k)
        n = counts.get((kind, eid), 0) if counts else None
        color = LIFT_COLOR if kind == "L" else PISTE[cat]
        style = (0, (4, 3)) if kind == "L" else ("dotted" if cat == "SkiRoad" else "solid")
        if counts is None:
            lw, alpha = 1.3, 0.85
        elif n:
            lw, alpha = 1.2 + 4.0 * n / max_n, 0.95
        else:
            lw, alpha = 0.8, 0.12
        if kind == "L" and eid in closed:
            color, alpha, lw = "#ec4647", 0.6, 1.0
        arrow = FancyArrowPatch(pos[a], pos[b], connectionstyle=f"arc3,rad={rad}",
                                arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                linestyle=style, alpha=alpha, shrinkA=9, shrinkB=9, zorder=2)
        ax.add_patch(arrow)
        if n:
            g = labels.setdefault((kind, a, b), {"parts": [], "rad": rad})
            g["parts"].append(f"{eid}×{n}")
            if abs(rad) > abs(g["rad"]):
                g["rad"] = rad
    for (kind, a, b), g in labels.items():
        rad = g["rad"]
        (x0, y0), (x1, y1) = ax.transData.transform([pos[a], pos[b]])
        mx = (x0 + x1) / 2 + 0.5 * rad * (y1 - y0)
        my = (y0 + y1) / 2 - 0.5 * rad * (x1 - x0)
        lx, ly = ax.transData.inverted().transform((mx, my))
        text = ("Lift " if kind == "L" else "") + " · ".join(g["parts"])
        ax.text(lx, ly, text, fontsize=7, color=TEXT, ha="center", va="center",
                fontstyle="italic" if kind == "L" else "normal",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=4)
    for nid, r in data.nodes.iterrows():
        hub = r.kind == "hub"
        ax.scatter([r.x], [r.elevation_m], s=110 if hub else 35, zorder=5,
                   color="#191919" if nid == BASE_NODE else ("#666666" if hub else "#bbbbbb"),
                   edgecolors="white", linewidths=2)
        if hub:
            ax.annotate(f"{nid} {r['name']}", (r.x, r.elevation_m), xytext=(6, 7),
                        textcoords="offset points", fontsize=7.5, color=TEXT, zorder=6)
    ax.set_ylabel("Elevation (m)")
    ax.set_xticks([])
    ax.grid(axis="x", visible=False)
    if title:
        ax.set_title(title, loc="left", pad=20)
    legend = [Line2D([0], [0], color=LIFT_COLOR, lw=1.5, ls=(0, (4, 3)), label="Lift (uphill)")]
    legend += [Line2D([0], [0], color=c, lw=2, ls="dotted" if k == "SkiRoad" else "solid",
                      label={"SkiRoad": "Ski road"}.get(k, k)) for k, c in PISTE.items()]
    if closed:
        legend.append(Line2D([0], [0], color="#ec4647", lw=1, ls=(0, (4, 3)), alpha=0.6,
                             label="Closed lift"))
    ax.legend(handles=legend, loc="lower left", fontsize=7.5, ncol=2)
    return ax


def solution_counts(sol: Solution) -> dict:
    c = {("L", l): n for l, n in sol.lift_trips.items() if n}
    c.update({("S", s): n for s, n in sol.slope_runs.items() if n})
    return c


def plot_route(data: ResortData, sol: Solution, path: Path, subtitle: str = ""):
    fig, ax = plt.subplots(figsize=(14, 8))
    title = f"Optimal route: {sol.scenario.label()} (objective {sol.objective:.1f})"
    draw_network(data, ax, solution_counts(sol), title, closed=sol.scenario.closed_lifts)
    if subtitle:
        ax.text(0, 1.012, subtitle, transform=ax.transAxes, fontsize=8.5, color=TEXT2, va="bottom")
    fig.savefig(path)
    plt.close(fig)


def _bars(ax, df: pd.DataFrame, value: str, series: list[str], labels: list[str], fmt="{:.0f}"):
    groups = list(df.index)
    n = len(series)
    width = min(0.8 / n, 0.32)
    for i, (col, lab) in enumerate(zip(series, labels)):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        vals = df[(value, col)] if n > 1 else df[value]
        bars = ax.bar(xs, vals, width=width, color=SERIES[i], label=lab,
                      edgecolor="white", linewidth=1.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(axis="x", visible=False)
    if fmt == "{:.0f}":
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def comparison_chart(df: pd.DataFrame, by: str, levels: list, labels: list[str],
                     panels: list[tuple[str, str, str]], title: str, path: Path):
    wide = df.pivot_table(index="skill", columns=by, values=[p[0] for p in panels], aggfunc="first")
    wide = wide.reindex(SKILLS)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4))
    for ax, (metric, ptitle, fmt) in zip(axes, panels):
        _bars(ax, wide, metric, levels, labels, fmt)
        ax.set_title(ptitle, loc="left")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=len(levels), fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def single_series_chart(df: pd.DataFrame, panels, title: str, path: Path):
    df = df.set_index("skill").reindex(SKILLS)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.2))
    for ax, (metric, ptitle, fmt) in zip(axes, panels):
        _bars(ax, df, metric, [metric], [ptitle], fmt)
        ax.set_title(ptitle, loc="left")
        ax.tick_params(axis="x", labelsize=7.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def budget_chart(df: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, skill in enumerate(SKILLS):
        d = df[df.skill == skill].sort_values("t_max")
        ax.plot(d.t_max, d.objective, color=SERIES[i], lw=2, marker="o", ms=4,
                mec="white", mew=1.5, label=skill, solid_capstyle="round")
        ax.annotate(skill, (d.t_max.iloc[-1], d.objective.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_xlabel("Session time budget T_max (min)")
    ax.set_ylabel("Net enjoyment (objective)")
    ax.set_title("Net enjoyment against the session time budget (weekday)", loc="left")
    ax.set_xlim(df.t_max.min() - 10, df.t_max.max() + 55)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
