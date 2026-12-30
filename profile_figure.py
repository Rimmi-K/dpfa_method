"""Combined r-DPFA and mc-DPFA figure for one comparison."""

import logging
import math

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from .mcdpfa.plots import HEATMAP_FONT, HEATMAP_TITLE, MAX_PATHWAY_LINE, SCC_LABEL, draw_linking_heatmap
from .rdpfa.plots import (
    CONTEXT_TITLE, DRF_PROFILE_COLORS, INFORMATIVE_PROFILE_COLORS, REDISTRIBUTION_TITLE,
    YDEV_LABEL, drf_pathway_counts, flux_shift_color, label_profile_pathways,
    label_redistribution_bars, redistribution_widths,
)


def _draw_stacked_bars(ax, values, height=0.66):
    left = np.zeros(len(values))
    for category, column in values.items():
        ax.barh(np.arange(len(values)), column, left=left, height=height,
                color=DRF_PROFILE_COLORS[category], edgecolor="white", linewidth=0.45,
                label=category)
        left += column.to_numpy()
    return left


def _fit_redistribution_labels(ax, pathways, segments):
    """Expand the compact x range only when reaction IDs need extra room."""
    renderer = ax.get_figure().canvas.get_renderer()
    labels = label_redistribution_bars(ax, pathways, segments, fontsize=7.5)
    padding = ax.bbox.width * 0.01
    for _ in range(3):
        rightmost = max((label.get_window_extent(renderer).x1 for label in labels), default=0.0)
        if rightmost + padding <= ax.bbox.x1:
            break
        x_right = ax.transData.inverted().transform((rightmost + padding, 0))[0]
        ax.set_xlim(right=x_right)
        for label in labels:
            label.remove()
        labels = label_redistribution_bars(ax, pathways, segments, fontsize=7.5)


def plot_combined_profiles(path, drf, segments, ranked_pathways, pathway_flux_diff, heatmap,
                           ydev_threshold=None, score="scc_adj", covered_pathways=(), *,
                           heatmap_title=HEATMAP_TITLE, metabolite_label="Linking metabolites"):
    """Render r-DPFA profiles and the scored pathways of the mc-DPFA heatmap."""
    pathways = list(dict.fromkeys([*ranked_pathways, *heatmap.index]))
    redistribution = redistribution_widths(segments).reindex(
        index=pathways, columns=INFORMATIVE_PROFILE_COLORS, fill_value=0.0
    )
    counts = drf_pathway_counts(drf).reindex(index=pathways, columns=DRF_PROFILE_COLORS, fill_value=0)
    redistribution = redistribution.loc[:, redistribution.any(axis=0)]
    counts = counts.loc[:, counts.any(axis=0)]
    present = [category for category in DRF_PROFILE_COLORS
               if category in counts or category in redistribution]
    heatmap = heatmap.reindex(pathways).dropna(axis="index", how="all")

    top_height = max(1.65, 0.34 * len(pathways), 0.20 * len(present))
    bottom_height = max(1.7, 0.28 * len(heatmap))
    width = max(13.5, 0.66 * heatmap.shape[1] + 3.1)
    bar_scale = min(1.0, 0.34 * len(pathways) / top_height)
    style = {
        "font.family": [HEATMAP_FONT, "Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "axes.edgecolor": "#777777",
        "axes.linewidth": 0.7,
        "axes.labelcolor": "#222222",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#222222",
        "figure.facecolor": "white",
    }

    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, top_height + bottom_height + 2.2), layout="constrained")
        outer = fig.add_gridspec(2, 1, height_ratios=(top_height, bottom_height), hspace=0.10)
        upper = outer[0].subgridspec(1, 3, width_ratios=(1.15, 1, 0.36), wspace=0.03)
        lower = outer[1].subgridspec(1, 2, width_ratios=(1, 0.024), wspace=0.015)
        ax_a = fig.add_subplot(upper[0])
        ax_b = fig.add_subplot(upper[1], sharey=ax_a)
        ax_legend = fig.add_subplot(upper[2])
        ax_c = fig.add_subplot(lower[0])
        ax_colorbar = fig.add_subplot(lower[1])

        contributions = _draw_stacked_bars(ax_a, redistribution, height=0.75 * bar_scale)
        if ydev_threshold is not None:
            ax_a.axvline(ydev_threshold, color="#666666", linewidth=0.8, linestyle=":")
        ax_a.set(yticks=np.arange(len(pathways)), ylim=(len(pathways) - 0.5, -0.5), xlabel=YDEV_LABEL)
        label_profile_pathways(ax_a, pathways, covered_pathways, wrap_width=MAX_PATHWAY_LINE)
        extent = max(float(contributions.max()), ydev_threshold or 0)
        x_right = 1.10 * extent if extent > 0 else 1
        if extent >= 5:
            x_right = math.ceil(2 * x_right) / 2
        ax_a.set_xlim(0, x_right)
        ax_a.tick_params(axis="y", length=0, pad=5, labelsize=9)

        shifts = (pathway_flux_diff.set_index("Pathways")["flux_difference"]
                  if pathway_flux_diff is not None else None)
        height = 0.66
        if shifts is not None:
            magnitudes = shifts.reindex(pathways).abs().fillna(0)
            maximum = magnitudes.max()
            if maximum > 0:
                height = (0.25 + 0.41 * magnitudes / maximum).to_numpy()
        totals = _draw_stacked_bars(ax_b, counts, height * bar_scale)
        maximum = float(totals.max())
        if shifts is not None:
            for row, (total, change) in enumerate(zip(totals, shifts.reindex(pathways))):
                if np.isfinite(change):
                    ax_b.annotate(f"{change:+.2f}", (total, row), xytext=(3, 0),
                                  textcoords="offset points", va="center", fontsize=8,
                                  color=flux_shift_color(change))
        upper_limit = math.ceil(maximum * 1.15 / 5) * 5 if maximum >= 10 else max(1, maximum * 1.25)
        ax_b.set(xlim=(0, upper_limit), xlabel="Number of reactions")
        ax_b.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax_b.tick_params(axis="y", left=False, labelleft=False)
        ax_b.spines["left"].set_visible(False)

        for ax in (ax_a, ax_b):
            ax.grid(False)
            ax.grid(axis="x", linestyle="--", color="#dddddd", linewidth=0.65)
            ax.set_axisbelow(True)

        ax_legend.axis("off")
        ax_legend.legend(
            handles=[Patch(facecolor=DRF_PROFILE_COLORS[category], label=category) for category in present],
            loc="center left", frameon=False, title="DRF class", title_fontsize=9, fontsize=9, borderaxespad=0,
        )

        if score == "scc_adj":
            draw_linking_heatmap(ax_c, heatmap, SCC_LABEL, ".2f", (-1, 1), ax_colorbar,
                                 metabolite_label=metabolite_label,
                                 annotation_suffixes=heatmap.attrs.get("annotation_suffixes"))
        else:
            draw_linking_heatmap(ax_c, heatmap, "log2FC", ".0f", cbar_ax=ax_colorbar,
                                 metabolite_label=metabolite_label,
                                 annotation_suffixes=heatmap.attrs.get("annotation_suffixes"))

        for ax, label, title in (
            (ax_a, "A", REDISTRIBUTION_TITLE),
            (ax_b, "B", CONTEXT_TITLE),
            (ax_c, "C", heatmap_title),
        ):
            pad = 24 if ax is ax_c and heatmap.attrs.get("column_blocks") else 9
            ax.set_title(f"{label}   {title}", loc="left", fontsize=12, fontweight="bold", pad=pad)

        fig.canvas.draw()
        fig.set_layout_engine("none")
        _fit_redistribution_labels(ax_a, pathways, segments)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    logging.info(f"Combined DPFA plot saved to {path}")
