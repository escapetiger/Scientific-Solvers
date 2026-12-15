"""Reproducible, offline Matplotlib figures for the three-family study."""

from pathlib import Path
from typing import Any

from scientific_solvers import dataset as ds
from scientific_solvers.strategy import METHODS

COLORS = {
    "classical": "#384B66",
    "neural": "#BE5931",
    "corrected": "#4877CB",
    "hybrid": "#007A69",
}
NAMES = {
    "classical": "Classical",
    "neural": "Neural",
    "corrected": "Global correction",
    "hybrid": "Hybrid",
}
MARKERS = dict(zip(METHODS, ("s", "^", "D", "o"), strict=True))
SHIFTS = {
    "id": "ID",
    "ood_parameter": "Parameter",
    "ood_condition": "Condition",
    "ood_geometry": "Geometry",
}
VARIANTS = {
    "no_partition": "No partition",
    "no_gate": "No direct gate",
    "no_correction": "Skip correction",
    "cold_correction": "Cold correction",
}
INK = "#182D40"
GREY = "#536476"
LINE = "#DCE3E9"


def _sheet(
    title: str, subtitle: str, pilot: bool, *, size: tuple[float, float] = (14.0, 7.8)
) -> Any:
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    fig = Figure(figsize=size, dpi=130, facecolor="white")
    fig.add_artist(
        Rectangle(
            (0.037, 0.865), 0.005, 0.092, transform=fig.transFigure, facecolor="#007A69"
        )
    )
    fig.text(0.055, 0.92, title, size=20, color=INK, weight="bold", ha="left")
    fig.text(0.055, 0.865, subtitle, size=11, color=GREY, ha="left")
    label = (
        "PILOT    /    Engineering check"
        if pilot
        else "DEVELOPMENT    /    Independent groups"
    )
    fig.text(0.967, 0.944, label, ha="right", color="#007A69", weight="bold", size=9)
    return fig


def _finish(fig: Any, path: Path, note: str, *, legend: bool = True) -> None:
    from matplotlib.lines import Line2D

    if legend:
        handles = [
            Line2D(
                [],
                [],
                color=COLORS[m],
                marker=MARKERS[m],
                markersize=7,
                linewidth=1.6,
                label=NAMES[m],
            )
            for m in METHODS
        ]
        fig.legend(
            handles=handles,
            ncols=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.055),
            frameon=False,
            fontsize=10,
            labelcolor=INK,
            columnspacing=3.0,
        )
    fig.text(0.5, 0.028, note, color=GREY, ha="center", size=9)
    with path.open("xb") as stream:
        fig.savefig(
            stream,
            format="png",
            backend="agg",
            metadata={"Software": "Scientific Solvers"},
        )
    fig.clear()


def _style(ax: Any, *, log: bool = True) -> None:
    if log:
        ax.set_yscale("log")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.set_axisbelow(True)
    ax.grid(which="major", axis="y", color=LINE, linewidth=0.8)
    ax.tick_params(which="both", axis="both", length=0, pad=5, labelsize=9, colors=GREY)


def _identity(cell: ds.Record) -> tuple[str, str, str]:
    return ds.text(cell["family"]), ds.text(cell["profile"]), ds.text(cell["method"])


def _num(row: ds.Record, k: str) -> float | None:
    val = ds.obj(row[k])["value"]
    return None if val is None else ds.number(val)


def _comparison(
    cells: dict[tuple[str, str, str], ds.Record],
    profiles: list[str],
    pilot: bool,
    output: Path,
) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator

    fig = _sheet(
        "Accuracy and warm query time",
        "Dots mark medians. Upper caps show the worst measured error or the 95th percentile of group latencies.",
        pilot,
        size=(14, 9.2),
    )
    axes = fig.subplots(2, 3, squeeze=False, sharey="row")
    fig.subplots_adjust(
        left=0.077, right=0.98, top=0.79, bottom=0.18, hspace=0.28, wspace=0.16
    )
    for col, family in enumerate(ds.BENCHMARKS):
        top = axes[0, col]
        bottom = axes[1, col]
        for ax in (top, bottom):
            _style(ax)
            ax.set_xlim(-0.49, len(profiles) - 0.51)
            ax.set_xticks(range(len(profiles)), [SHIFTS[s] for s in profiles])
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        top.set_title(family.title(), size=14, pad=12, color=INK, weight="bold")
        if not col:
            top.set_ylabel("Relative error (%)", labelpad=9, fontsize=11, color=INK)
            bottom.set_ylabel("Warm latency (ms)", labelpad=9, fontsize=11, color=INK)
        for i, p in enumerate(profiles):
            threshold = 5 if p == "id" else 10
            top.hlines(
                threshold,
                i - 0.44,
                i + 0.44,
                linestyles="--",
                colors=GREY,
                linewidth=1.25,
            )
            for j, m in enumerate(METHODS):
                x = i + (j - 1.5) * 0.19
                r = cells[family, p, m]
                for ax, scale, v, w in (
                    (top, 100, _num(r, "error_median"), r["worst"]),
                    (bottom, 1, _num(r, "warm_median_ms"), _num(r, "warm_p95_ms")),
                ):
                    if v is None or w is None or v <= 0:
                        continue
                    a, b = v * scale, ds.number(w) * scale
                    color = COLORS[m]
                    ax.vlines(x, a, b, color=color, linewidth=1.9, zorder=3)
                    ax.hlines(b, x - 0.045, x + 0.045, color=color, linewidth=1.7)
                    ax.scatter(
                        [x],
                        [a],
                        s=56,
                        color=color,
                        marker=MARKERS[m],
                        zorder=4,
                        edgecolor="white",
                        linewidth=0.65,
                    )
    _finish(
        fig,
        output / "comparison.png",
        "Both rows use log scales. Dashed lines mark 5% ID and 10% shifted targets. Each warm group median uses three queries.",
    )


def _passes(
    cells: dict[tuple[str, str, str], ds.Record],
    profiles: list[str],
    pilot: bool,
    output: Path,
) -> None:
    fig = _sheet(
        "Accuracy on every scheduled group",
        "Pass fractions include missing fields and failed runs in the denominator. Bars show descriptive 95% Wilson intervals.",
        pilot,
    )
    axes = fig.subplots(1, 3, squeeze=False)
    fig.subplots_adjust(left=0.095, right=0.965, top=0.775, bottom=0.19, wspace=0.16)
    for col, family in enumerate(ds.BENCHMARKS):
        ax = axes[0, col]
        _style(ax, log=False)
        ax.grid(False)
        ax.set_title(family.title(), size=14, pad=14, color=INK, weight="bold")
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.grid(axis="x", color=LINE, linewidth=0.7)
        ax.set_yticks(
            range(len(profiles)),
            [SHIFTS[p] for p in profiles] if col == 0 else [""] * len(profiles),
        )
        ax.set_ylim(len(profiles) - 0.45, -0.55)
        for i, p in enumerate(profiles):
            if i % 2 == 0:
                ax.axhspan(i - 0.46, i + 0.46, color="#F3F6F9", zorder=-1)
            for j, m in enumerate(METHODS):
                r = ds.obj(cells[family, p, m]["pass"])
                y = i + (j - 1.5) * 0.205
                a, b = (ds.number(x) * 100 for x in ds.items(r["wilson"]))
                rate = 100 * ds.number(r["fraction"])
                ax.hlines(y, a, b, color=COLORS[m], linewidth=2.2)
                ax.scatter(
                    rate,
                    y,
                    marker=MARKERS[m],
                    color=COLORS[m],
                    s=45,
                    edgecolor="white",
                    linewidth=0.65,
                    zorder=4,
                )
                ax.text(
                    a - 2.5 if a > 19 else b + 2.5,
                    y,
                    str(r["count"]) + "/" + str(r["denominator"]),
                    ha="right" if a > 19 else "left",
                    va="center",
                    size=8.5,
                    color=COLORS[m],
                )
    _finish(
        fig,
        output / "pass-rates.png",
        "The intervals describe sampling uncertainty within a cell. Repeated timings never increase the sample size.",
    )


def _grid(
    title: str, subtitle: str, profiles: list[str], pilot: bool
) -> tuple[Any, Any]:
    fig = _sheet(title, subtitle, pilot, size=(14, 10.4))
    axes = fig.subplots(3, len(profiles), squeeze=False, sharey="row")
    fig.subplots_adjust(
        left=0.09, right=0.966, top=0.792, bottom=0.153, hspace=0.29, wspace=0.13
    )
    for i, family in enumerate(ds.BENCHMARKS):
        for j, p in enumerate(profiles):
            ax = axes[i, j]
            _style(ax)
            if i == 0:
                ax.set_title(SHIFTS[p], size=13, pad=11, color=INK, weight="bold")
            if j == 0:
                ax.set_ylabel(
                    family.title(), color=INK, size=11, labelpad=10, weight="bold"
                )
    return fig, axes


def _cost(
    cells: dict[tuple[str, str, str], ds.Record],
    profiles: list[str],
    report: ds.Record,
    pilot: bool,
    output: Path,
) -> None:
    from matplotlib.ticker import FuncFormatter

    fig, axes = _grid(
        "Total seconds by query count",
        "Log scales on both axes. Dashed curves mark routes that missed at least one group in that population.",
        profiles,
        pilot,
    )
    q = ds.items(report["query_counts"])
    for i, family in enumerate(ds.BENCHMARKS):
        for j, p in enumerate(profiles):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_xticks([1, 100, 10000, 1000000], ["1", "100", "10k", "1M"])
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda x, pos: f"{x:,.0f}" if x >= 1 else f"{x:g}")
            )
            for m in METHODS:
                cell = cells[family, p, m]
                cost = ds.obj(cell["lifecycle"])
                if cost["costs"] is None:
                    continue
                ax.plot(
                    q,
                    ds.items(cost["costs"]),
                    color=COLORS[m],
                    lw=1.9,
                    linestyle="-" if ds.obj(cell["pass"])["fraction"] == 1 else "--",
                    marker=MARKERS[m],
                    markersize=4.5,
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                )
    _finish(
        fig,
        output / "lifecycle.png",
        "One retained process. Include original generation and training for learned routes, calibration for the hybrid and an initial cold query for all routes.",
    )


def _trajectory(
    cells: dict[tuple[str, str, str], ds.Record],
    profiles: list[str],
    pilot: bool,
    output: Path,
) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator

    fig = _sheet(
        "Mean error along the trajectory",
        "Each dot averages measurable spatial errors at the same time. Only the three positive checkpoints enter the primary score.",
        pilot,
        size=(14.0, 7.8),
    )
    axes = fig.subplots(2, len(profiles), squeeze=False, sharey="row")
    fig.subplots_adjust(
        left=0.084, right=0.965, top=0.755, bottom=0.19, hspace=0.28, wspace=0.15
    )
    for i, family in enumerate(("heat", "transport")):
        for j, p in enumerate(profiles):
            ax = axes[i, j]
            _style(ax)
            if not i:
                ax.set_title(SHIFTS[p], size=13, pad=10, color=INK, weight="bold")
            if not j:
                ax.set_ylabel(
                    family.title() + " (%)",
                    color=INK,
                    size=11,
                    labelpad=10,
                    weight="bold",
                )
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
            ax.set_xticks(ds.TIMES, ["0", ".0625", ".125", ".25"])
            ax.set_xlim(-0.013, 0.263)
            ax.axvspan(-0.013, 0.015, color="#F0F4F7")
            ax.hlines(
                5 if p == "id" else 10,
                0.0625,
                0.25,
                colors=GREY,
                linestyles="--",
                linewidth=1,
            )
            for m in METHODS:
                points = ds.rows(cells[family, p, m]["checkpoints"])
                if not points:
                    continue
                vals = [ds.obj(r["relative"])["mean"] for r in points]
                ax.plot(
                    [r["time"] for r in points],
                    [None if v is None or v == 0 else ds.number(v) * 100 for v in vals],
                    color=COLORS[m],
                    lw=1.8,
                    marker=MARKERS[m],
                    markersize=5.8,
                    markeredgecolor="white",
                    markeredgewidth=0.55,
                )
    _finish(
        fig,
        output / "trajectories.png",
        "Error uses a log scale. Dashed lines show the proposed reference targets. Curves can coincide when the routes return the same field.",
    )


def _effects(report: ds.Record, profiles: list[str], pilot: bool, output: Path) -> None:
    fig = _sheet(
        "Which mechanisms changed the outcome?",
        "Variant minus hybrid. Horizontal bars are paired 95% bootstrap intervals. A dot on the vertical line means zero measured change.",
        pilot,
        size=(14, 11),
    )
    axes = fig.subplots(1, 3, squeeze=False)
    fig.subplots_adjust(left=0.22, right=0.976, top=0.80, bottom=0.105, wspace=0.13)
    effects = {
        (ds.text(r["family"]), ds.text(r["profile"]), ds.text(r["left"])): r
        for r in ds.rows(report["contrasts"])
        if r["left"] in VARIANTS
    }
    bands = [(f, p) for f in ds.BENCHMARKS for p in profiles]
    colors = ("#32597A", "#B75029", "#147665", "#85609A")
    for col, (metric, title, scale) in enumerate(
        (
            ("error", "Mean error (pp)", 100.0),
            ("pass", "Pass rate (pp)", 100.0),
            ("warm_median_ms", "Median latency (ms)", 1.0),
        )
    ):
        ax = axes[0, col]
        _style(ax, log=False)
        ax.set_title(title, pad=13, size=12, color=INK, weight="bold")
        ax.set_ylim(len(bands) - 0.50, -0.5)
        ax.grid(False)
        ax.axvline(0, color=GREY, lw=1)
        ax.set_yticks(
            range(len(bands)),
            [f.title() + "   /   " + SHIFTS[p] for f, p in bands]
            if col == 0
            else [""] * len(bands),
        )
        for i, (family, p) in enumerate(bands):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#F1F5F7", zorder=-1)
            for j, m in enumerate(VARIANTS):
                value = ds.obj(effects[family, p, m][metric])
                if value["value"] is None:
                    continue
                color = colors[j]
                y = i + (j - 1.5) * 0.202
                if value["interval"] is not None:
                    lo, hi = (scale * ds.number(x) for x in ds.items(value["interval"]))
                    ax.hlines(y, lo, hi, color=color, linewidth=1.55)
                ax.scatter(
                    scale * ds.number(value["value"]),
                    y,
                    color=color,
                    s=21,
                    edgecolor="white",
                    linewidth=0.35,
                    zorder=4,
                )
        lower, upper = ax.get_xlim()
        if max(abs(lower), abs(upper)) < 1e-8:
            ax.set_xlim(-1, 1)
        ax.locator_params(axis="x", nbins=5)
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D(
                [], [], color=c, marker="o", markersize=6, linewidth=1.6, label=label
            )
            for c, label in zip(colors, VARIANTS.values(), strict=True)
        ],
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        frameon=False,
        fontsize=10,
        labelcolor=INK,
        columnspacing=3.0,
    )
    _finish(
        fig,
        output / "mechanisms.png",
        "pp = percentage points. Effects are descriptive. A constant zero contrast does not establish equivalence.",
        legend=False,
    )


def figures(report: ds.Record, output: Path) -> None:
    pilot = report["scope"] == "pilot"
    profiles = list(SHIFTS)[:2] if pilot else list(SHIFTS)
    cells = {_identity(r): r for r in ds.rows(report["cells"])}
    _comparison(cells, profiles, pilot, output)
    _passes(cells, profiles, pilot, output)
    _trajectory(cells, profiles, pilot, output)
    _cost(cells, profiles, report, pilot, output)
    _effects(report, profiles, pilot, output)
