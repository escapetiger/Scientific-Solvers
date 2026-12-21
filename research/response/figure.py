"""Plot measured maxima over the two development cohorts, excluding stress cases."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

INK = "#162e44"
SUB = "#425c70"
BEFORE, NEURAL, HYBRID = "#98512c", "#255eb2", "#007667"
GRID = "#dbe6eb"
FAMILIES = ("Poisson", "Heat", "Transport")
PROFILES = ("id", "ood_parameter", "ood_condition", "ood_geometry")
LABELS = ("In distribution", "Parameter shift", "Condition shift", "Geometry shift")
ROUTES = ("prior", "neural", "hybrid")


def peaks(data, family, profile):
    cell = [
        r for r in data if r["family"] == family.lower() and r["profile"] == profile
    ]
    caps = {float(r["limit"]) for r in cell}
    if len(caps) != 1:
        raise ValueError("Inconsistent targets")
    values = []
    for route in ROUTES:
        rr = [r for r in cell if r["route"] == route]
        if len(rr) != 2 or sum(int(r["n"]) for r in rr) != 128:
            raise ValueError("Expected paired 64-case cells in both cohorts")
        values.append(100 * max(float(r["peak"]) for r in rr))
    return *values, 100 * caps.pop()


def draw(source, target):
    with source.open() as file:
        data = [
            r
            for r in csv.DictReader(file)
            if r["split"] in ("confirm-1", "replicate-1")
        ]
    fig = plt.figure(figsize=(12.8, 7.45), facecolor="white", dpi=140)
    fig.text(
        0.037,
        0.935,
        "Peak relative L² error across 1,536 development problems",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.037,
        0.884,
        "Each row covers 128 matched inputs across two independent cohorts. Smaller errors are better.",
        fontsize=12,
        color=SUB,
    )
    ax = fig.add_axes((0.241, 0.153, 0.402, 0.627))
    ax.set_xscale("log")
    ax.set_xlim(0.10, 340)
    ax.set_ylim(-0.54, 12.34)
    ax.set_xticks(
        [0.1, 0.3, 1, 3, 10, 30, 100, 300],
        ["0.1%", "0.3%", "1%", "3%", "10%", "30%", "100%", "300%"],
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", colors=SUB, labelsize=10, length=0, pad=8)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.85)
    axis = ax.get_yaxis_transform()
    columns = (1.17, 1.385, 1.601, 1.813)
    colors = (BEFORE, NEURAL, HYBRID, SUB)
    markers = ("o", "s", "D", "|")
    for x, name, color, shape in zip(
        columns, ("Prior", "Neural", "Hybrid", "Target"), colors, markers, strict=True
    ):
        ax.text(
            x,
            13.07,
            name,
            ha="right",
            va="center",
            color=color,
            fontsize=11,
            weight="bold",
            transform=axis,
        )
        ax.plot(
            x - (0.105 if name == "Prior" else 0.145),
            13.07,
            marker=shape,
            ms=7 if shape != "|" else 12,
            color=color,
            clip_on=False,
            transform=axis,
            linestyle="none",
            mew=1.6,
        )
    for x, label in (
        (-0.51, "Equation"),
        (-0.301, "Input group"),
        (0, "Maximum error  ·  log scale"),
    ):
        ax.text(
            x,
            13.07,
            label,
            color=SUB,
            fontsize=11,
            weight="bold",
            va="center",
            transform=axis,
        )
    for i, family in enumerate(FAMILIES):
        top = 11.8 - 4.4 * i
        ax.plot(
            [-0.51, 1.813],
            [top + 0.65] * 2,
            transform=axis,
            clip_on=False,
            color=GRID,
            lw=1.1,
        )
        ax.text(
            -0.51,
            top,
            family,
            weight="bold",
            color=INK,
            fontsize=11.5,
            va="center",
            transform=axis,
        )
        for j, profile in enumerate(PROFILES):
            y = top - j
            ax.text(
                -0.301,
                y,
                LABELS[j],
                color=SUB,
                fontsize=10.6,
                va="center",
                transform=axis,
            )
            row = peaks(data, family, profile)
            ax.plot(
                [row[0], row[1]],
                [y + 0.25, y - 0.25],
                color="#b7c8d3",
                lw=1.6,
                zorder=1,
            )
            for k, (x, v, c, m) in enumerate(
                zip(columns, row, colors, markers, strict=True)
            ):
                ax.plot(
                    v,
                    y + (0.25, -0.25, 0.0, 0.0)[k],
                    marker=m,
                    ms=(5.8, 5.3, 5.0, 15)[k],
                    markeredgecolor=c if k == 3 else "white",
                    color=c,
                    mew=1.6 if k == 3 else 0.65,
                    linestyle="none",
                    zorder=3,
                )
                label = (
                    f"{v:.0f}%" if k == 3 else f"{v:.2f}%" if k == 0 else f"{v:.3f}%"
                )
                ax.text(
                    x,
                    y,
                    label,
                    ha="right",
                    va="center",
                    fontsize=10.7,
                    color=c,
                    transform=axis,
                )
    fig.text(
        0.037,
        0.045,
        "Continuous physical L² error at steady state or the worst positive checkpoint. Targets are provisional. Stress tests are separate.",
        color=SUB,
        fontsize=10.4,
    )
    with target.open("xb") as file:
        fig.savefig(
            file, format="png", metadata={"Title": "Three-family development accuracy"}
        )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draw(args.cells, args.out)
