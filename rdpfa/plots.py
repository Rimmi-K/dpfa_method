"""
rdpfa.plots — reaction-level DPFA visualization.

Provides:
- DRF bar chart by metabolic pathways (plot_regulation_counts)
- Pathway-level flux sum comparison (analyze_pathway_flux_difference)
- Lexicographic pathway ranking, inherited by mc-DPFA (rank_pathways_lexicographic)
- Exchange flux comparison across tissues (analyze_exchange_flux_changes)
- Multi-tissue flux summary table (create_flux_summary_table)

Called from analysis.py after run_analysis().
"""

import os
import logging
import textwrap
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from ..utils.flux_utils import DRF_CLASS_COLORS, DRF_SIGNIFICANT_CATEGORIES, solve_fluxes

REDISTRIBUTION_TITLE = "r-DPFA: Pathway redistribution profile"
CONTEXT_TITLE = "r-DPFA: Pathway state profile"
YDEV_LABEL = r"$Y_{P}^{\mathrm{dev}}$"
INFORMATIVE_PROFILE_COLORS = {
    "Reversed": "#8E6BBF",
    "Counter Increased": "#E68A00",
    "Counter Decreased": "#D95F02",
    "Major Increased": "#1F78B4",
    "Major Decreased": "#2B5C8F",
    "Minor Increased": "#6BAED6",
    "Minor Decreased": "#7FA6C9",
}
DRF_PROFILE_COLORS = {
    **INFORMATIVE_PROFILE_COLORS,
    "Expected Increased": "#D9D9D9",
    "Expected Decreased": "#BDBDBD",
    "Unchanged": "#E5E5E5",
    "Off": "#FCBBA1",
    "On": "#A1D99B",
}


def _explode_pathways(df: pd.DataFrame) -> pd.DataFrame:
    """Explode pathways column and deduplicate reaction×pathway pairs.

    "Pathways" is always joined with "; " (analysis.py: "; ".join(Pathways_list)),
    so splitting on ";" (then stripping) round-trips it exactly. "|" is normalized
    to ";" too, for any caller feeding one of those instead. NOT " / " -- unlike
    ";"/"|", " / " can be part of a single, genuine pathway *name* (e.g. this
    model's own "Lipopolysaccharide Biosynthesis / Recycling" subsystem), so
    treating it as a second delimiter used to silently shred that pathway into two
    bogus fragments ("Lipopolysaccharide Biosynthesis", "Recycling") everywhere
    this function is used (rank_pathways_lexicographic, pathway_flux_diff,
    rdpfa.pathway_significance, plot_regulation_counts, ...) -- the real pathway
    then never appeared anywhere under its own name."""
    if "Pathways" not in df.columns:
        return df

    out = df.copy()
    out["Pathways"] = out["Pathways"].fillna("").astype(str)
    out["Pathways"] = out["Pathways"].str.replace("|", ";", regex=False)
    out["Pathways"] = out["Pathways"].str.split(";")
    out = out.explode("Pathways")
    out["Pathways"] = out["Pathways"].str.strip()
    out = out[out["Pathways"] != ""]

    if "reaction_id" in out.columns:
        out = out.drop_duplicates(subset=["reaction_id", "Pathways"], keep="first")

    return out


def rank_pathways_lexicographic(
    df: pd.DataFrame,
    pathway_flux_diff: pd.DataFrame,
    pathway_db,
    pathway_merging: Optional[Dict[str, List[str]]] = None,
    candidate_pathways: Optional[List[str]] = None,
    min_reactions: int = 3,
    pathway_L: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Rank pathways for r-DPFA display order (also inherited by mc-DPFA when both
    modules run for the same tissue: pass the returned Pathways order as
    pathways_filter to analyze_mets_turnover).

    Primary key: f_P = |DRF(P)| / |R(P)|, the fraction of the pathway's annotated
    reactions classified as differentially regulated (DRF_category in
    utils.flux_utils.DRF_SIGNIFICANT_CATEGORIES = the informative set: Reversed and Counter,
    Major, Minor Increased/Decreased; On/Off are not counted -- for reactions carrying flux in this
    comparison), descending — captures breadth of reorganisation.
    Tie-break: log2fc_flux_diff = |L_P| = |log2(T_P^A / T_P^B)|, the pathway-level
    flux fold-change in log2 space (T_P^A/T_P^B are pathway_flux_diff's
    flux_experimental/flux_control sums) — descending, captures magnitude of
    reorganisation on the same log2 scale the DRF threshold uses
    (utils.flux_utils), replacing the old abs_flux_diff (raw,
    unnormalised |flux_experimental - flux_control|) tie-break. pathway_L, when
    given, should be rdpfa.pathway_significance's per-pathway L_P dict (Pathways ->
    L_P) — pathways missing from it (or with NaN, i.e. T_P^B < epsilon) fall back to
    0.0, sorting them to the bottom of ties. If pathway_L is omitted entirely,
    log2fc_flux_diff is computed directly from pathway_flux_diff here instead, so
    this function still works standalone (e.g. from tests) without the
    significance module.
    Pathways with |R(P)| < min_reactions are excluded (small-sample artefacts).

    R(P) is the set of reactions pathway_db has annotated to the pathway that are
    present in the two models (active or not; since 2026-10-23, before: the whole
    graph annotation) — summed across a merged group's constituent raw subsystems
    via pathway_merging.

    Run-level data-quality metrics (coverage, structural KEGG-pathway overlap) are
    NOT in this table -- they're global to the comparison, not per-pathway, so they
    live in their own report (see rdpfa.quality_metrics, called separately from
    analysis.py).

    Returns columns [Pathways, n_reactions, n_drf, f_P, log2fc_flux_diff,
    abs_flux_diff, n_increased, n_decreased, n_on, n_off, (n_reversed)], sorted
    with the most-reorganised pathway first. abs_flux_diff is kept as an
    informational column (plot_regulation_counts still reads the raw
    pathway_flux_diff table directly) but no longer drives sort order.
    n_increased/n_decreased/n_on/n_off/n_reversed are the per-pathway reaction
    counts behind n_drf's total (n_drf = their sum; n_increased/n_decreased
    count Major Increased/Major Decreased only), restricted the same way
    (active + annotated to this pathway) -- n_reversed is dropped from the
    result entirely if it's 0 for every candidate pathway in THIS call (it's
    usually a rare category; an always-0 column would just be noise), so its
    presence is data-dependent, unlike the other four.
    """
    columns = [
        "Pathways", "n_reactions", "n_drf", "f_P", "log2fc_flux_diff", "abs_flux_diff",
        "n_increased", "n_decreased", "n_on", "n_off", "n_reversed",
    ]
    if "Pathways" not in df.columns or "DRF_category" not in df.columns:
        return pd.DataFrame(columns=columns)

    exploded = _explode_pathways(df)
    candidates = sorted(exploded["Pathways"].unique())
    if candidate_pathways is not None:
        candidates = [p for p in candidates if p in candidate_pathways]

    flux_diff_dict = (
        dict(zip(pathway_flux_diff["Pathways"], pathway_flux_diff["flux_difference"]))
        if pathway_flux_diff is not None and not pathway_flux_diff.empty else {}
    )
    if pathway_L is not None:
        log2fc_dict = pathway_L
    elif pathway_flux_diff is not None and not pathway_flux_diff.empty:
        eps = 1e-6
        log2fc_dict = {
            row["Pathways"]: (
                np.log2(max(row["flux_experimental"], eps) / row["flux_control"])
                if row["flux_control"] >= eps else np.nan
            )
            for _, row in pathway_flux_diff.iterrows()
        }
    else:
        log2fc_dict = {}

    rows = []
    for pathway in candidates:
        annotated_rxns = set(pathway_db.get_reactions_for_pathway_group(pathway, pathway_merging))
        pw_df = exploded[exploded["Pathways"] == pathway]
        pw_annotated_df = pw_df[pw_df["reaction_id"].isin(annotated_rxns)]
        n_reactions = int(pw_annotated_df["reaction_id"].nunique())
        if n_reactions < min_reactions:
            continue

        drf_rxns = set(pw_annotated_df.loc[pw_annotated_df["DRF_category"].isin(DRF_SIGNIFICANT_CATEGORIES), "reaction_id"])
        category_counts = pw_annotated_df["DRF_category"].value_counts()

        l_p = log2fc_dict.get(pathway, np.nan)
        rows.append({
            "Pathways": pathway,
            "n_reactions": n_reactions,
            "n_drf": len(drf_rxns),
            "f_P": len(drf_rxns) / n_reactions,
            "log2fc_flux_diff": abs(l_p) if pd.notna(l_p) else 0.0,
            "abs_flux_diff": abs(flux_diff_dict.get(pathway, 0.0)),
            "n_increased": int(category_counts.get("Major Increased", 0)),
            "n_decreased": int(category_counts.get("Major Decreased", 0)),
            "n_on": int(category_counts.get("On", 0)),
            "n_off": int(category_counts.get("Off", 0)),
            "n_reversed": int(category_counts.get("Reversed", 0)),
        })

    ranking = pd.DataFrame(rows, columns=columns)
    if not ranking.empty and not (ranking["n_reversed"] != 0).any():
        ranking = ranking.drop(columns=["n_reversed"])
    if ranking.empty:
        return ranking

    return ranking.sort_values(
        by=["f_P", "log2fc_flux_diff"], ascending=[False, False]
    ).reset_index(drop=True)


# Figure height grows with the number of pathways shown, so any number of pathways fits
# (2026-10-01; before, the figure was a fixed 6 x 2.5 in and bars overlapped beyond ~10).
PLOT_ROW_HEIGHT_IN = 0.62     # inches per pathway row
PLOT_BASE_HEIGHT_IN = 1.0     # axis labels / margins
PLOT_MIN_HEIGHT_IN = 2.5      # the old fixed height, kept as the minimum
PLOT_WIDTH_IN = 11.0


def _profile_size(pathway_count: int) -> tuple[float, float]:
    return PLOT_WIDTH_IN, max(PLOT_MIN_HEIGHT_IN, PLOT_BASE_HEIGHT_IN + PLOT_ROW_HEIGHT_IN * pathway_count)


def drf_pathway_counts(df: pd.DataFrame) -> pd.DataFrame:
    reactions = _explode_pathways(df)
    plotted = reactions[reactions["DRF_category"].isin(DRF_PROFILE_COLORS)]
    return plotted.groupby(["Pathways", "DRF_category"]).size().unstack(fill_value=0)


def flux_shift_color(change: float) -> str:
    return "darkred" if change >= 0 else "darkblue"


def label_profile_pathways(ax, pathways, covered_pathways=(), wrap_width=None, **style):
    labels = [textwrap.fill(path, wrap_width, break_long_words=False) if wrap_width else path for path in pathways]
    ax.set_yticklabels([label + " *" if path in covered_pathways else label
                       for path, label in zip(pathways, labels)], **style)
    if any(path in covered_pathways for path in pathways):
        ax.set_xlabel(ax.get_xlabel() + "\n* Informative DRFs covered by a pathway with higher " + YDEV_LABEL)


def plot_regulation_counts(df: pd.DataFrame, output_dir: str, tissue: str,
                           pathways_filter=None, pathway_flux_diff=None,
                           xlim: tuple = None, file_suffix: str = "", covered_pathways=()) -> Optional[str]:
    """
    DRF bar chart grouped by metabolic pathway: x = number of reactions per DRF category
    (stacked, DRF_PROFILE_COLORS), bar thickness proportional to the pathway's total-flux
    shift |flux_difference| = |T_P^A - T_P^B| (normalized to 5-15 pt), labelled with
    flux_difference at the bar end.

    Shows exactly pathways_filter, in that order (rdpfa_summary_<tissue>.csv's pathway set:
    Y_P^dev-ranked and -thresholded upstream, see rdpfa.pathway_ydev, optionally
    top_k-trimmed). No further filtering and no limit on the number of pathways happens
    here: the figure height scales with the pathway count (PLOT_ROW_HEIGHT_IN per row).
    Returns the path to rdpfa_state_<tissue><suffix>.png when a chart is drawn.
    """
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.sans-serif'] = ['Arial']
    sns.set(style="whitegrid", font_scale=0.8)

    color_dict = DRF_PROFILE_COLORS

    if 'Pathways' not in df.columns or 'DRF_category' not in df.columns:
        logging.warning("No pathways or DRF_category for plotting.")
        return

    if pathway_flux_diff is not None:
        flux_table = pathway_flux_diff[['Pathways', 'flux_experimental', 'flux_control', 'flux_difference']].copy()
        flux_table = flux_table.rename(columns={
            'flux_experimental': '∑Experimental_flux',
            'flux_control': '∑Control_flux',
            'flux_difference': 'Difference'
        })
        flux_table_path = os.path.join(output_dir, f'pathway_flux_values_{tissue}.csv')
        flux_table.to_csv(flux_table_path, index=False)
        logging.info(f"Flux values table saved: {flux_table_path}")

    counts = drf_pathway_counts(df)
    if pathways_filter is not None:
        counts = counts.loc[counts.index.isin(pathways_filter)]
        counts = counts.loc[:, counts.any(axis=0)]

    if pathways_filter is not None:
        pathway_order = [p for p in pathways_filter if p in counts.index]
        if pathways_filter and not pathway_order:
            # pathways_filter had entries, but none matched a DRF-classified
            # reaction's own "Pathways" value in df -- almost certainly a
            # name mismatch between wherever pathways_filter came from and
            # df's own Pathways column (the kind of bug _explode_pathways's
            # " / " delimiter used to cause), not "nothing to plot".
            sample = list(pathways_filter)[:5]
            logging.warning(
                f"[{tissue}] plot_regulation_counts: pathways_filter has "
                f"{len(pathways_filter)} pathway(s) (e.g. {sample}) but none of "
                "them matched df's own Pathways values -- check for a name mismatch."
            )
    else:
        pathway_order = list(counts.index)

    counts = counts.reindex(pathway_order)

    if not pathway_order:
        # Was previously silent: an empty pathway_order still made it all the
        # way to plt.savefig(), producing a technically-valid but visually
        # blank/broken-looking rdpfa_state_<tissue>.png (no bars, no y-ticks) -- easy
        # to mistake for "the chart isn't being built at all". Log why and skip
        # writing a file instead.
        filter_desc = (
            "None (all pathways)" if pathways_filter is None
            else f"{len(pathways_filter)} pathway(s)"
        )
        logging.warning(
            f"[{tissue}] plot_regulation_counts: no pathways to plot after "
            f"filtering (pathways_filter={filter_desc}) -- skipping rdpfa_state_{tissue}{file_suffix}.png"
        )
        return

    bar_heights_pt = {}
    min_pt, max_pt = 5, 15

    if pathway_flux_diff is not None and not pathway_flux_diff.empty:
        flux_diff_dict = dict(zip(
            pathway_flux_diff['Pathways'],
            abs(pathway_flux_diff['flux_difference'])
        ))
        relevant_diffs = [flux_diff_dict.get(p, 0) for p in pathway_order]
        max_diff = max(relevant_diffs) if relevant_diffs else 1.0
        for pathway in pathway_order:
            diff = flux_diff_dict.get(pathway, 0)
            normalized = (diff / max_diff) * (max_pt - min_pt) + min_pt if max_diff > 0 else min_pt
            bar_heights_pt[pathway] = normalized
    else:
        bar_heights_pt = {p: 20 for p in pathway_order}

    fig, ax = plt.subplots(figsize=_profile_size(len(pathway_order)))

    y_positions = np.arange(len(pathway_order))
    categories = [c for c in color_dict.keys() if c in counts.columns]

    fig_height_inches = fig.get_size_inches()[1]
    n_pathways = len(pathway_order)
    data_height_inches = fig_height_inches / (n_pathways + 1)
    pts_to_data = (1/72.) / data_height_inches

    left = np.zeros(len(pathway_order))

    for category in categories:
        if category not in counts.columns:
            continue
        values = counts[category].values
        heights = [bar_heights_pt[p] * pts_to_data for p in pathway_order]
        ax.barh(y_positions, values, height=heights, left=left,
                color=color_dict[category], label=category,
                edgecolor='white', linewidth=0.5)
        left += values

    ax.set_yticks(y_positions)
    ax.set_title(CONTEXT_TITLE, fontsize=12, fontweight="bold", loc="left")
    ax.set_xlabel('Number of reactions', fontsize=10, fontfamily='Arial')
    label_profile_pathways(ax, pathway_order, covered_pathways, fontsize=9, fontfamily="Arial")
    ax.tick_params(axis='x', labelsize=8)

    if xlim is not None:
        ax.set_xlim(xlim)

    for label in ax.get_xticklabels():
        label.set_fontfamily('Arial')

    ax.set_ylim(len(pathway_order) - 0.5, -0.5)

    if pathway_flux_diff is not None and not pathway_flux_diff.empty:
        flux_diff_dict = dict(zip(
            pathway_flux_diff['Pathways'],
            pathway_flux_diff['flux_difference']
        ))
        bar_totals = counts.sum(axis=1)

        for i, pathway in enumerate(pathway_order):
            if pathway in flux_diff_dict:
                delta_flux = flux_diff_dict[pathway]
                bar_end_x = bar_totals[pathway]
                text = f'+{delta_flux:.2f}' if delta_flux >= 0 else f'{delta_flux:.2f}'
                # same logic as the bars: an increase is red, a decrease is blue
                color = flux_shift_color(delta_flux)
                ax.text(bar_end_x + 0.8, y_positions[i], text,
                        va='center', ha='left', fontsize=8, fontfamily='Arial',
                        color=color, fontweight='normal',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                  edgecolor='none', alpha=0.85))

    legend = ax.legend(fontsize=8, frameon=True, edgecolor='gray',
                       loc='upper left', bbox_to_anchor=(1.02, 1))
    legend.get_frame().set_alpha(0.95)
    for text in legend.get_texts():
        text.set_fontfamily('Arial')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'plots', f'rdpfa_state_{tissue}{file_suffix}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches=fig.bbox_inches)
    plt.close()
    logging.info(f"Plot saved to {plot_path}")
    return plot_path


YDEV_CHART_LINES_INSIDE = 2    # lines of reaction ids that fit the height of a bar
YDEV_CHART_LABEL_FONTSIZE = 8  # reaction ids (bold)
YDEV_CHART_PATHWAY_FONTSIZE = 9


def _segment_label(reaction_ids: str) -> str:
    """Every reaction id of the segment, in the order given (largest contribution first)."""
    return ", ".join(r for r in str(reaction_ids).split(";") if r)


def _text_width(ax, renderer, text: str, **kwargs) -> float:
    """Width of `text` in data units of the x axis."""
    t = ax.text(0, 0, text, **kwargs)
    box = t.get_window_extent(renderer=renderer)
    t.remove()
    to_data = ax.transData.inverted()
    return float(to_data.transform((box.x1, 0))[0] - to_data.transform((box.x0, 0))[0])


def _wrap_ids(ax, renderer, label: str, max_width: float, **kwargs) -> List[str]:
    """Break "a, b, c" into lines no wider than max_width (an id is never split)."""
    lines, current = [], ""
    for rid in label.split(", "):
        candidate = f"{current}, {rid}" if current else rid
        if current and _text_width(ax, renderer, candidate + ",", **kwargs) > max_width:
            lines.append(current + ",")
            current = rid
        else:
            current = candidate
    return lines + [current] if current else lines


def _readable_on(color: str) -> str:
    """White text on a dark fill, dark text on a light one."""
    r, g, b = mcolors.to_rgb(color)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.6 else "#1a1a1a"


def _readable_on_white(color: str) -> tuple:
    """The segment's colour for a label written after the bar; a light colour is darkened."""
    rgb = mcolors.to_rgb(color)
    return rgb if _readable_on(color) == "white" else tuple(0.55 * c for c in rgb)


def redistribution_widths(segments: pd.DataFrame) -> pd.DataFrame:
    return segments.pivot_table(index="Pathways", columns="DRF_class", values="sum_u",
                                aggfunc="sum", fill_value=0.0)


def label_redistribution_bars(ax, pathways, segments, fontsize=YDEV_CHART_LABEL_FONTSIZE):
    """Place and return reaction ID labels inside or beside their bars."""
    labels = {(r.Pathways, r.DRF_class): _segment_label(r.reaction_ids) for r in segments.itertuples()}
    fig = ax.get_figure()
    renderer = fig.canvas.get_renderer()
    font = dict(fontsize=fontsize, fontweight="bold")
    right_edges = np.zeros(len(pathways))
    outside = [[] for _ in pathways]
    artists = []

    for container in ax.containers:
        category = container.get_label()
        for i, patch in enumerate(container.patches):
            left, y = patch.get_xy()
            width, height = patch.get_width(), patch.get_height()
            right_edges[i] = max(right_edges[i], left + width)
            text = labels.get((pathways[i], category))
            if not text or width <= 0:
                continue
            color = patch.get_facecolor()
            lines = _wrap_ids(ax, renderer, text, 0.94 * width, **font)
            bar_height_px = abs(ax.transData.transform((0, height))[1] - ax.transData.transform((0, 0))[1])
            text_height_px = len(lines) * fontsize * 1.05 * fig.dpi / 72
            if (len(lines) <= YDEV_CHART_LINES_INSIDE and text_height_px <= bar_height_px
                    and all(_text_width(ax, renderer, line, **font) <= 0.97 * width for line in lines)):
                artists.append(ax.text(left + width / 2, y + height / 2, "\n".join(lines),
                                       ha="center", va="center", color=_readable_on(color),
                                       linespacing=1.05, **font))
            else:
                outside[i].append((color, text))

    x_right = ax.get_xlim()[1]
    gap = 0.012 * right_edges.max()
    for i, items in enumerate(outside):
        if not items:
            continue
        x = right_edges[i] + gap
        # Reserve enough width for the longest ID in each color, then give
        # longer lists more of the remaining space.
        widths = np.array([_text_width(ax, renderer, text, **font) for _, text in items])
        minimum = np.array([
            max(_text_width(ax, renderer, reaction + ",", **font) for reaction in text.split(", "))
            for _, text in items
        ])
        free = max(0, x_right - x - 1.5 * gap * (len(items) - 1) - minimum.sum())
        shares = minimum + free * widths / widths.sum()
        for (color, text), share in zip(items, shares):
            lines = _wrap_ids(ax, renderer, text, share, **font)
            artists.append(ax.text(x, i, "\n".join(lines), ha="left", va="center",
                                   color=_readable_on_white(color), linespacing=1.05, **font))
            x += max(_text_width(ax, renderer, line, **font) for line in lines) + 1.5 * gap
    return artists


def plot_ydev_pages(segments: pd.DataFrame, pages: List[List[str]], output_dir: str, tissue: str,
                    ydev_threshold: Optional[float] = None, file_stem: str = "rdpfa_redistr",
                    covered_pathways=()) -> List[str]:
    """
    One chart per page of pathways (rdpfa.pathway_ydev.pathway_pages): a horizontal bar per
    pathway of length Y_P^dev, split by DRF class (Reversed, Counter, Major, Minor -- the width of
    a segment is the class's summed contribution u_r), each segment labelled with ALL its reaction
    ids, largest contribution first. `segments` is rdpfa.pathway_ydev.pathway_class_segments();
    With split_direction=True the palette matches the corresponding context profile.
    A label goes inside its segment when it fits there in YDEV_CHART_LINES_INSIDE lines; otherwise
    it is written after the bar, in the segment's colour, wrapped to the free width.
    Returns paths to the redistribution profile and its additional page.
    Custom score exports retain their numbered filenames.
    """
    paths = []
    if segments is None or segments.empty or not pages:
        logging.warning(f"[{tissue}] plot_ydev_pages: nothing to plot")
        return paths
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    colors = {**DRF_CLASS_COLORS, **INFORMATIVE_PROFILE_COLORS}
    present = set(segments["DRF_class"])
    classes = [c for c in {**INFORMATIVE_PROFILE_COLORS, **DRF_CLASS_COLORS} if c in present]
    width = redistribution_widths(segments).reindex(columns=classes)
    x_max = float(width.sum(axis=1).reindex([p for page in pages for p in page]).max())
    with sns.axes_style("white"):
        for k, page in enumerate(pages, start=1):
            page = [p for p in page if p in width.index]
            if not page:
                continue
            fig, ax = plt.subplots(figsize=_profile_size(len(page)))
            y = np.arange(len(page))
            left = np.zeros(len(page))
            for cls in classes:
                values = width.loc[page, cls].to_numpy()
                ax.barh(y, values, left=left, height=0.62, color=colors[cls], label=cls,
                        edgecolor="white", linewidth=0.8)
                left += values
            if ydev_threshold is not None:
                ax.axvline(ydev_threshold, color="#52514e", linewidth=0.8, linestyle=":")
            ax.set_yticks(y)
            ax.set_ylim(len(page) - 0.5, -0.5)
            ax.set_xlim(0, x_max * 1.45)
            ax.set_xlabel(YDEV_LABEL, fontsize=10)
            label_profile_pathways(ax, page, covered_pathways, fontsize=YDEV_CHART_PATHWAY_FONTSIZE)
            ax.tick_params(axis="x", labelsize=8)
            ax.set_title(REDISTRIBUTION_TITLE, fontsize=12, fontweight="bold", loc="left")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.legend(fontsize=8, frameon=False, loc="lower right", title="DRF class", title_fontsize=8)
            # the labels are measured, so the axes must have their final size first
            fig.tight_layout()
            label_redistribution_bars(ax, page, segments)
            suffix = rdpfa_page_suffix(k) if file_stem == "rdpfa_redistr" else f"_page{k}"
            path = os.path.join(output_dir, 'plots', f'{file_stem}_{tissue}{suffix}.png')
            fig.savefig(path, dpi=300, bbox_inches=fig.bbox_inches)
            plt.close(fig)
            logging.info(f"Plot saved to {path}")
            paths.append(path)
    return paths


def rdpfa_page_suffix(page_number: int) -> str:
    if page_number == 1:
        return ""
    if page_number == 2:
        return "_additional"
    return f"_additional{page_number - 1}"


THROUGHPUT_COLORS = {"up": "#2a78d6", "down": "#eb6834"}   # Lambda_P > 0 / < 0


def plot_throughput_pages(table: pd.DataFrame, pages: List[List[str]], output_dir: str, tissue: str,
                          lambda_threshold: Optional[float] = None,
                          file_stem: str = "pathway_scores", value: str = "Lambda_P") -> List[str]:
    """
    One chart per page of pathways (rdpfa.pathway_throughput.throughput_pages): a horizontal bar
    per pathway of length `value` -- "Lambda_P" (signed, -1 ... 1) or "Delta_F" (flux units) --
    coloured by its sign and labelled with the raw L_P and the two total fluxes. One bar per
    pathway, no segments: there are no classes at pathway level. `table` is
    rdpfa.pathway_throughput.compute_pathway_throughput().
    Files: plots/<file_stem>_<tissue>_page<k>.png; returns their paths.
    """
    paths = []
    if table is None or table.empty or not pages:
        logging.warning(f"[{tissue}] plot_throughput_pages: nothing to plot")
        return paths
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    rows = table.set_index("Pathways")
    relative = value == "Lambda_P"
    x_abs = float(rows.loc[[p for page in pages for p in page if p in rows.index], value].abs().max()) or 1.0
    with sns.axes_style("white"):
        for k, page in enumerate(pages, start=1):
            page = [p for p in page if p in rows.index]
            if not page:
                continue
            fig, ax = plt.subplots(figsize=(11.0, max(PLOT_MIN_HEIGHT_IN, PLOT_BASE_HEIGHT_IN + 0.62 * len(page))))
            y = np.arange(len(page))
            span = 1.0 if relative else x_abs
            values = rows.loc[page, value].to_numpy(dtype=float)
            ax.barh(y, values, height=0.62, edgecolor="white", linewidth=0.8,
                    color=[THROUGHPUT_COLORS["up"] if v >= 0 else THROUGHPUT_COLORS["down"] for v in values])
            for i, pathway in enumerate(page):
                r = rows.loc[pathway]
                l_p = "n/a" if pd.isna(r["L_P"]) else f"{r['L_P']:+.2f}"
                text = f"L_P {l_p}   F {r['flux_control']:.3g} -> {r['flux_experimental']:.3g}"
                ax.text(1.04 * span, y[i], text, ha="left", va="center", fontsize=6.5, color="#52514e")
            ax.axvline(0, color="#52514e", linewidth=0.8)
            if relative and lambda_threshold is not None:
                for x in (-lambda_threshold, lambda_threshold):
                    ax.axvline(x, color="#52514e", linewidth=0.8, linestyle=":")
            ax.set_yticks(y)
            ax.set_yticklabels(page, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(-1.02 * span, 1.75 * span)
            if relative:
                ax.set_xticks([-1, -0.5, 0, 0.5, 1])
                ax.set_xlabel("Lambda_P = (F_exp - rho~ F_ctrl) / (F_exp + rho~ F_ctrl)", fontsize=9)
            else:
                ax.set_xlabel("Delta_F_P = F_exp - rho~ F_ctrl (flux units)", fontsize=9)
            ax.tick_params(axis="x", labelsize=8)
            rho = float(rows["rho_tilde"].iloc[0])
            ax.set_title(f"{tissue}: centred throughput (rho~ = {rho:.3f}), page {k} of {len(pages)}",
                         fontsize=10, loc="left")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.tight_layout()
            path = os.path.join(output_dir, 'plots', f'{file_stem}_{tissue}_page{k}.png')
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            logging.info(f"Plot saved to {path}")
            paths.append(path)
    return paths


def compute_pathway_flux_diff(merged_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Pure computation behind analyze_pathway_flux_difference() below -- summed
    absolute fluxes per pathway and experimental-control difference, no file write,
    no threshold filter. Returns the full [Pathways, flux_control, flux_experimental,
    flux_difference] table (every pathway present in merged_df, unfiltered) or None
    if merged_df is missing the required columns.
    """
    if not {'Pathways', 'flux_control', 'flux_experimental'}.issubset(merged_df.columns):
        logging.warning("Pathway flux analysis skipped (missing flux data).")
        return None

    exploded = _explode_pathways(merged_df)

    path_sums = exploded.groupby('Pathways')[['flux_control', 'flux_experimental']].apply(
        lambda x: x.abs().sum()
    ).reset_index()

    path_sums['flux_control'] = path_sums['flux_control'].where(path_sums['flux_control'] >= 1e-6, 0)
    path_sums['flux_experimental'] = path_sums['flux_experimental'].where(path_sums['flux_experimental'] >= 1e-6, 0)
    path_sums['flux_difference'] = path_sums['flux_experimental'] - path_sums['flux_control']

    return path_sums


def analyze_pathway_flux_difference(merged_df: pd.DataFrame, output_dir: str,
                                    tissue: str, threshold: float = 1.0,
                                    excluded_pathways: Optional[List[str]] = None,
                                    allowed_pathways: Optional[List[str]] = None) -> pd.DataFrame:
    """Compute summed absolute fluxes per pathway and experimental-control difference.
    excluded_pathways / allowed_pathways are the config's pathway_filter (blacklist / whitelist):
    such a pathway is in neither pathway_flux_diff_<tissue>.csv nor the returned table (and so not
    in pathway_flux_values_<tissue>.csv, which plot_regulation_counts writes from it)."""
    path_sums = compute_pathway_flux_diff(merged_df)
    if path_sums is None:
        return None
    if excluded_pathways:
        path_sums = path_sums[~path_sums['Pathways'].isin(set(excluded_pathways))]
    if allowed_pathways is not None:
        path_sums = path_sums[path_sums['Pathways'].isin(set(allowed_pathways))]
    path_sums = path_sums.reset_index(drop=True)

    filtered = path_sums[abs(path_sums['flux_difference']) > threshold]
    filtered = filtered.sort_values(by='flux_difference', ascending=False)

    out_path = os.path.join(output_dir, f'pathway_flux_diff_{tissue}.csv')
    path_sums.to_csv(out_path, index=False)
    logging.info(f"Pathway flux difference saved: {out_path}")

    return filtered


def analyze_exchange_flux_changes(tissue_configs: list, model, output_dir: str):
    """
    Compare EX_* exchange fluxes between experimental and control models across all tissues.
    Saves exchange_flux_changes.csv with per-reaction flux differences.
    """
    from ..utils.io_utils import load_model_any
    os.makedirs(output_dir, exist_ok=True)

    all_rows = []
    exchange_ids = {r.id for r in model.reactions if r.id.startswith("EX_")}

    for cfg in tissue_configs:
        tissue = cfg.get("tissue", "unknown")
        try:
            control = load_model_any(cfg["control_model"])
            experimental = load_model_any(cfg["experimental_model"])
            control_fluxes = solve_fluxes(control)            # same solution as the DRF fluxes
            experimental_fluxes = solve_fluxes(experimental)

            for rxn_id in exchange_ids:
                control_flux = float(control_fluxes.get(rxn_id, 0.0))
                experimental_flux = float(experimental_fluxes.get(rxn_id, 0.0))
                if abs(control_flux) < 1e-6 and abs(experimental_flux) < 1e-6:
                    continue
                rxn = model.reactions.get_by_id(rxn_id)
                all_rows.append({
                    "tissue": tissue,
                    "reaction_id": rxn_id,
                    "reaction_name": rxn.name,
                    "flux_control": control_flux,
                    "flux_experimental": experimental_flux,
                    "flux_diff": experimental_flux - control_flux,
                })
        except Exception as e:
            logging.warning(f"[{tissue}] Exchange flux analysis failed: {e}")

    if not all_rows:
        logging.warning("No exchange flux data to save.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    out_path = os.path.join(output_dir, "exchange_flux_changes.csv")
    df.to_csv(out_path, index=False)
    logging.info(f"Exchange flux changes saved: {out_path}")
    return df


def create_flux_summary_table(tissue_flux_dfs: dict, output_dir: str):
    """Aggregate pathway flux sums across all tissues into a single CSV."""
    os.makedirs(output_dir, exist_ok=True)

    summary_rows = []
    for tissue, df in tissue_flux_dfs.items():
        if df is not None and not df.empty:
            df_copy = df.copy()
            df_copy['Tissue'] = tissue
            summary_rows.append(df_copy)

    if not summary_rows:
        logging.warning("No flux data to create summary table")
        return

    summary_table = pd.concat(summary_rows, ignore_index=True)
    summary_table = summary_table[['Tissue', 'Pathways', '∑Experimental_flux', '∑Control_flux', 'Difference']]
    summary_table = summary_table.sort_values(['Tissue', 'Pathways'])

    for col in ['∑Experimental_flux', '∑Control_flux', 'Difference']:
        summary_table[col] = summary_table[col].round(1)

    out_path = os.path.join(output_dir, 'pathway_flux_summary_all_tissues.csv')
    summary_table.to_csv(out_path, index=False)
    logging.info(f"Summary flux table saved: {out_path}")

    return summary_table
