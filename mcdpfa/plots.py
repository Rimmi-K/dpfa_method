"""
mcdpfa.plots — metabolite-centered DPFA visualization.

Provides heatmaps of metabolite flux log2FC grouped by metabolic pathway.
Called from mcdpfa.core after analyze_mets_turnover() computes the data.
"""

import os
import logging
import math
import re
import textwrap
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import matplotlib.transforms as mtransforms
from matplotlib.patches import Rectangle


MAX_METABOLITE_NAME = 20   # length limit used for legacy CSV column labels
MAX_PATHWAY_LINE = 40      # pathway names wrap at word boundaries
HEATMAP_FONT = "Arial"     # font of the SCC_adj heatmap
HEATMAP_CELL_HEIGHT = 0.29 # height of one heatmap row, inches (two lines of a pathway name fit)
HEATMAP_TITLE = "mc-DPFA: Linking-metabolite redistribution map"
SCC_LABEL = r"$C_{m,P}^{\mathrm{adj}}$"


def metabolite_axis_labels(df: pd.DataFrame, max_name: int = MAX_METABOLITE_NAME) -> dict:
    """
    Legacy CSV label for each name: its metabolite ID(s) without compartment suffixes
    when the name exceeds max_name characters. Names are kept when IDs are unavailable.
    """
    if "metabolite_id" not in df.columns:
        return {}
    # the id is written without its compartment suffix: dhap_c -> dhap, xu5p__D_c -> xu5p__D
    ids = df.groupby("Metabolites")["metabolite_id"].agg(
        lambda s: "/".join(sorted({re.sub(r"_[a-z]{1,2}$", "", str(i)) for i in s})))
    return {name: (name if len(str(name)) <= max_name else ids[name]) for name in ids.index}


def _record_linking_evidence(table: pd.DataFrame, evidence: pd.DataFrame) -> None:
    marked = evidence.stack()
    table.attrs["linking_evidence"] = frozenset(marked.index[marked])


def merge_identical_metabolites(heatmap_df: pd.DataFrame, tolerance: int = 0,
                                labels: dict = None, evidence: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Merge identical rounded profiles across all displayed pathways, including missing cells.
    Track whether all or only some members of a merged cell passed the selection gates.
    labels: optional {metabolite name: label} applied to each member of a group.
    """
    labels = labels or {}
    blocks = heatmap_df.attrs.get("column_blocks", {})
    df_t = heatmap_df.T
    df_rounded = df_t.round(tolerance)

    def make_group_key(row):
        values = tuple(x if pd.notna(x) else 'NA' for x in row)
        return (blocks[row.name], *values) if blocks else values

    df_rounded['_group_key'] = df_rounded.apply(make_group_key, axis=1)

    merged_data = {}
    merged_evidence = {}
    partial_evidence = set()
    suffixes = heatmap_df.attrs.get("annotation_suffixes", {})
    merged_suffixes = {}
    merged_blocks = {}
    order = {}
    if evidence is not None:
        evidence = evidence.reindex_like(heatmap_df).eq(True) & heatmap_df.notna()
    for _, group in df_rounded.groupby('_group_key'):
        metabolite_names = group.index.tolist()
        representative = df_t.loc[metabolite_names[0]]
        if representative.isna().all():
            continue
        combined_name = ', '.join(str(labels.get(m, m)) for m in metabolite_names)
        merged_data[combined_name] = representative
        if blocks:
            block = blocks[metabolite_names[0]]
            merged_blocks[combined_name] = block
            passing = evidence[metabolite_names].any(axis=1) if evidence is not None else representative.notna()
            scores = representative[passing] if passing.any() else representative.dropna()
            dominant = scores.loc[scores.abs().idxmax()]
            first = heatmap_df.index.get_loc(scores.index[0])
            order[combined_name] = (block, dominant < 0, first, -abs(dominant), combined_name)
        if evidence is not None:
            marks = evidence[metabolite_names]
            unanimous = marks.all(axis=1)
            merged_evidence[combined_name] = unanimous
            partial_evidence.update((pathway, combined_name) for pathway in marks.index[marks.any(axis=1) & ~unanimous])
        if suffixes:
            for pathway in representative.dropna().index:
                marks = dict.fromkeys(suffixes.get((pathway, name), "") for name in metabolite_names)
                suffix = "".join(marks)
                if suffix:
                    merged_suffixes[pathway, combined_name] = suffix

    columns = sorted(merged_data, key=order.get) if blocks else list(merged_data)
    result = pd.DataFrame(merged_data, index=heatmap_df.index, columns=columns)
    if merged_evidence:
        _record_linking_evidence(result, pd.DataFrame(merged_evidence))
        result.attrs["partial_linking_evidence"] = frozenset(partial_evidence)
    if merged_suffixes:
        result.attrs["annotation_suffixes"] = merged_suffixes
    if merged_blocks:
        result.attrs["column_blocks"] = merged_blocks
    return result


def draw_linking_heatmap(ax, table: pd.DataFrame, value_label: str, annot_fmt: str,
                         value_limits=None, cbar_ax=None, *, metabolite_label="Linking metabolites",
                         annotation_suffixes=None):
    if table.empty:
        ax.set_axis_off()
        if cbar_ax is not None:
            cbar_ax.set_axis_off()
        ax.text(0.5, 0.5, f"No {metabolite_label.lower()} met the turnover-change criteria",
                transform=ax.transAxes, ha="center", va="center", fontfamily=HEATMAP_FONT)
        return
    annotations = None
    if annotation_suffixes is None:
        annotation_suffixes = table.attrs.get("annotation_suffixes", {})
    partial_evidence = table.attrs.get("partial_linking_evidence", frozenset())
    if annotation_suffixes or partial_evidence:
        annotations = table.copy().astype(object)
        for row, pathway in enumerate(table.index):
            for column, metabolite in enumerate(table.columns):
                value = table.iat[row, column]
                cell = (pathway, metabolite)
                annotations.iat[row, column] = (
                    "" if pd.isna(value) else
                    format(value, annot_fmt) + annotation_suffixes.get(cell, "")
                    + ("†" if cell in partial_evidence else "")
                )
    sns.heatmap(
        table, ax=ax, cmap=plt.get_cmap("coolwarm").with_extremes(bad="#f5f5f5"),
        center=0, linewidths=0.5, linecolor="white",
        annot=True if annotations is None else annotations, fmt=annot_fmt if annotations is None else "",
        annot_kws={"fontsize": 8, "fontfamily": HEATMAP_FONT}, cbar_ax=cbar_ax,
        cbar_kws={"label": value_label, "pad": 0.02},
        xticklabels=[textwrap.fill(str(label), 30, break_long_words=False) for label in table.columns],
        yticklabels=[textwrap.fill(str(label), MAX_PATHWAY_LINE, break_long_words=False) for label in table.index],
        **({"vmin": value_limits[0], "vmax": value_limits[1]} if value_limits else {}),
    )
    ax.grid(False)
    ax.tick_params(axis="both", length=0, pad=4, labelsize=9)
    for label in ax.get_xticklabels():
        label.set(rotation=60, ha="right", rotation_mode="anchor", fontfamily=HEATMAP_FONT)
    for label in ax.get_yticklabels():
        label.set(rotation=0, fontfamily=HEATMAP_FONT)
    xlabel = metabolite_label
    evidence = table.attrs.get("linking_evidence")
    blocks = table.attrs.get("column_blocks")
    if blocks:
        block_values = [blocks[name] for name in table]
        for block, label in enumerate(("Linking", "Other candidates")):
            columns = [i for i, member in enumerate(block_values) if member == block]
            if columns:
                ax.text((columns[0] + columns[-1] + 1) / 2, 1.018, label,
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=9, fontweight="semibold", fontfamily=HEATMAP_FONT)
        stroke = [path_effects.withStroke(linewidth=2.5, foreground="white")]
        if set(block_values) == {0, 1}:
            ax.axvline(block_values.index(1), ls="--", lw=1.2, color="#222222",
                       zorder=5, path_effects=stroke)
        for pathway, metabolite in evidence or ():
            x, y = table.columns.get_loc(metabolite), table.index.get_loc(pathway)
            ax.add_patch(Rectangle((x + 0.045, y + 0.075), 0.91, 0.85, fill=False,
                                   edgecolor="#222222", lw=0.85, path_effects=stroke))
        notes = ["Outline marks cells passing both turnover criteria"]
        if partial_evidence:
            notes.append("† Some metabolites pass")
        if any("‡" in suffix for suffix in annotation_suffixes.values()):
            notes.append("‡ Shared DRF support")
        xlabel = " · ".join(notes)
    elif evidence is not None:
        for label in ax.texts:
            x, y = label.get_position()
            if (table.index[int(y)], table.columns[int(x)]) in evidence:
                label.set_fontweight("bold")
        if partial_evidence:
            xlabel += "\nBold values pass for all metabolites in the column · † Some pass"
        elif len(evidence) < int(table.notna().to_numpy().sum()):
            xlabel += "\nBold values pass the turnover-change criteria"
    ax.set_xlabel(xlabel, fontsize=10, fontfamily=HEATMAP_FONT)
    ax.set_ylabel("")
    cbar = ax.collections[0].colorbar
    cbar.ax.set_ylabel(value_label, fontsize=10, fontfamily=HEATMAP_FONT)
    cbar.ax.tick_params(labelsize=9)


def plot_fluxsum_log2fc_heatmap(df: pd.DataFrame, tissue: str, output_dir: str,
                                pathways_filter=None,
                                merge_identical: bool = True,
                                value_column: str = "log2FC_fluxsum", value_label: str = "log2FC",
                                annot_fmt: str = ".0f", value_limits=None, merge_decimals: int = 0,
                                bold_pathways=None, file_suffix: str = "",
                                heatmap_tables: list[pd.DataFrame] | None = None,
                                show_empty: bool = False, *, title: str = HEATMAP_TITLE,
                                metabolite_label: str = "Linking metabolites") -> str | None:
    """
    Heatmap of a metabolite x pathway score (mcPFA output).
    Rows = pathways, columns = metabolites. Saves PNG and filtered CSV and returns the PNG path.
    Rows with no scores are omitted. When supplied, heatmap_tables collects the
    display matrix for the combined figure.

    value_column/value_label/annot_fmt/value_limits/merge_decimals select what is drawn:
    the defaults are the legacy log2FC of the flux sums; mcdpfa.core passes
    value_column="SCC_adj", value_label=SCC_LABEL, annot_fmt=".2f", value_limits=(-1, 1),
    merge_decimals=2 for the growth-centred symmetric change (bounded in [-1, 1]).
    bold_pathways: row labels to set in bold (the Y_dev-significant pathways when the map is
    extended with further pathways); None = no label is emphasised.
    file_suffix ("" for the first page of pathways, "_page2", ...) goes into both file names.
    """
    plots_dir = os.path.join(output_dir, "plots")
    pathway_column = "Pathway Group" if df is not None and "Pathway Group" in df else "Metabolic Pathways"
    heatmap_df = (pd.DataFrame() if df is None or df.empty else
                  df.pivot_table(index=pathway_column, columns="Metabolites", values=value_column, aggfunc="mean"))

    if heatmap_df.empty and not show_empty:
        logging.warning(f"[{tissue}] plot_fluxsum_log2fc_heatmap: empty pivot, skipping.")
        return

    if show_empty and pathways_filter is not None:
        heatmap_df = heatmap_df.reindex(pd.Index(pathways_filter, name=pathway_column))
    elif pathways_filter is not None:
        available_pathways = [p for p in pathways_filter if p in heatmap_df.index]
        if available_pathways:
            heatmap_df = heatmap_df.reindex(available_pathways)
        else:
            logging.warning(f"[{tissue}] No pathways matched filter; using all pathways.")

    heatmap_df = heatmap_df.dropna(axis="index", how="all")
    evidence = None
    if not heatmap_df.empty and "map_linking_evidence" in df:
        evidence = (df.pivot_table(index=pathway_column, columns="Metabolites",
                                   values="map_linking_evidence", aggfunc="any")
                    .reindex_like(heatmap_df).eq(True))
    if df is not None:
        for attribute in ("annotation_suffixes", "column_blocks"):
            if df.attrs.get(attribute):
                heatmap_df.attrs[attribute] = df.attrs[attribute]

    if heatmap_df.empty:
        csv_table = heatmap_df.copy()
    elif merge_identical:
        csv_labels = None if heatmap_df.attrs.get("column_blocks") else metabolite_axis_labels(df)
        logging.info(f"[{tissue}] Before merging: {len(heatmap_df.columns)} metabolites")
        csv_table = merge_identical_metabolites(heatmap_df, tolerance=merge_decimals, labels=csv_labels,
                                               evidence=evidence)
        heatmap_df = merge_identical_metabolites(heatmap_df, tolerance=merge_decimals, evidence=evidence)
        logging.info(f"[{tissue}] After merging: {len(heatmap_df.columns)} metabolite groups")
    else:
        csv_table = heatmap_df.rename(columns=metabolite_axis_labels(df))
        if evidence is not None:
            _record_linking_evidence(heatmap_df, evidence)

    os.makedirs(plots_dir, exist_ok=True)
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [HEATMAP_FONT, 'Liberation Sans', 'DejaVu Sans']

    tissue_lower = str.lower(tissue)
    if tissue_lower == "liver":
        fig_width, fig_height = 7, 2.5
    elif tissue_lower == "breast":
        fig_width, fig_height = 7, 3.0
    else:
        fig_width, fig_height = 7, 2.7

    # The fixed sizes above were tuned for a handful of metabolites; grow the figure with the
    # table so that many columns / rows (mc_dpfa_min_pathway_coverage = 1) stay readable.
    n_rows, n_cols = heatmap_df.shape
    fig_width = max(fig_width, 0.64 * n_cols + 3.4)
    fig_height = max(fig_height, HEATMAP_CELL_HEIGHT * n_rows + 2.2)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    draw_linking_heatmap(ax, heatmap_df, value_label, annot_fmt, value_limits,
                         metabolite_label=metabolite_label,
                         annotation_suffixes=heatmap_df.attrs.get("annotation_suffixes"))
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left",
                 pad=24 if heatmap_df.attrs.get("column_blocks") else None)
    bold = set(bold_pathways) if bold_pathways else set()
    for name, label in zip(heatmap_df.index, ax.get_yticklabels()):
        if name in bold:
            label.set_fontweight('bold')

    plt.tight_layout()
    # The space taken by the metabolite labels is known only after the layout, so the figure
    # height is corrected until every row is HEATMAP_CELL_HEIGHT high.
    for _ in range(3 if n_rows and n_cols else 0):
        fig.canvas.draw()
        axes_height = ax.get_position().height * fig.get_figheight()
        fig.set_figheight(fig.get_figheight() + HEATMAP_CELL_HEIGHT * n_rows - axes_height)
        plt.tight_layout()

    out_png = os.path.join(plots_dir, f"mcPFA_heatmap_{tissue}{file_suffix}.png")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"mcPFA heatmap saved: {out_png}")

    csv_path = os.path.join(output_dir, f"mcdpfa_filtered_{tissue}{file_suffix}.csv")
    csv_table.to_csv(csv_path)
    logging.info(f"Filtered mcPFA data saved: {csv_path}")
    if heatmap_tables is not None:
        heatmap_tables.append(heatmap_df)
    return out_png


def plot_fluxsum_log2fc_heatmap_mets(df: pd.DataFrame, tissue: str, output_dir: str,
                                     metabolites_filter=None, min_pathway_values=1,
                                     merge_identical: bool = True):
    """
    Heatmap of flux log2FC filtered to a set of key metabolites.
    Columns = key metabolites, rows = all pathways that contain them.
    Saves PNG and filtered CSV.
    """
    if df is None or df.empty:
        logging.warning(f"[{tissue}] plot_fluxsum_log2fc_heatmap_mets: empty DataFrame, skipping.")
        return

    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.sans-serif'] = ['Arial']

    pathway_column = "Pathway Group" if "Pathway Group" in df.columns else "Metabolic Pathways"

    heatmap_df = df.pivot_table(
        index=pathway_column,
        columns="Metabolites",
        values="log2FC_fluxsum",
        aggfunc="mean"
    )

    if heatmap_df.empty:
        logging.warning(f"[{tissue}] plot_fluxsum_log2fc_heatmap_mets: empty pivot, skipping.")
        return

    if metabolites_filter is None:
        metabolites_filter = [
            'ATP', 'ADP', 'NADH', 'NADPH', 'Flavin adenine dinucleotide reduced',
            'pyruvate', '(S)-lactate', 'L-Lactate', 'D-Glucose 6-phosphate',
            'D-ribulose 5-phosphate(2-)', 'Acetyl-CoA', 'Citrate', '(S)-malate(2-)',
            'Succinate', '2-Oxoglutarate', 'L-glutamate(-1)', 'L-glutamine',
            'L-aspartate(1-)'
        ]

    available_metabolites = [m for m in metabolites_filter if m in heatmap_df.columns]
    if available_metabolites:
        heatmap_df = heatmap_df[available_metabolites]
        logging.info(f"[{tissue}] Filtered to {len(available_metabolites)} key metabolites")
    else:
        logging.warning(f"[{tissue}] No metabolites matched filter; using all metabolites.")

    pathway_content = heatmap_df.notna().sum(axis=1)
    heatmap_df = heatmap_df[pathway_content >= min_pathway_values]

    if heatmap_df.empty:
        logging.warning(f"[{tissue}] No data after filtering, skipping.")
        return

    if merge_identical:
        logging.info(f"[{tissue}] Before merging: {len(heatmap_df.columns)} metabolites")
        heatmap_df = merge_identical_metabolites(heatmap_df)
        logging.info(f"[{tissue}] After merging: {len(heatmap_df.columns)} metabolite groups")

    n_pathways = len(heatmap_df.index)
    fig_width = 10
    fig_height = max(3, n_pathways * 0.3)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    sns.heatmap(
        heatmap_df,
        cmap="coolwarm", center=0,
        linewidths=0.3, linecolor="gray",
        cbar_kws={"label": "log2FC", "pad": 0.02, "shrink": 0.7},
        annot=True, fmt=".1f",
        annot_kws={"size": 7, "family": "Arial"},
        ax=ax
    )

    tick_rotation = -45
    leader_angle = tick_rotation
    leader_len_pts = 5
    leader_lw = 0.9
    leader_color = "gray"

    ax.tick_params(axis='x', rotation=tick_rotation, labelsize=8, pad=-3)

    offset = mtransforms.ScaledTranslation(-5/72, 0, fig.dpi_scale_trans)
    for label in ax.get_xticklabels():
        label.set_fontfamily('Arial')
        label.set_horizontalalignment('right')
        label.set_rotation_mode('anchor')
        label.set_transform(label.get_transform() + offset)

    x_centers = np.arange(heatmap_df.shape[1]) + 0.5
    dx = leader_len_pts * math.cos(math.radians(leader_angle))
    dy = leader_len_pts * math.sin(math.radians(leader_angle))

    for x in x_centers:
        ax.annotate(
            '', xy=(x, 0), xycoords=ax.get_xaxis_transform(),
            xytext=(dx, dy), textcoords='offset points',
            arrowprops=dict(arrowstyle='-', lw=leader_lw, color=leader_color,
                            shrinkA=0, shrinkB=0),
            annotation_clip=False
        )

    ax.set_xlabel("Key Metabolites", fontsize=10, fontfamily='Arial', fontweight='bold')
    ax.set_ylabel("Metabolic Pathways", fontsize=10, fontfamily='Arial', fontweight='bold')
    ax.tick_params(axis='y', rotation=0, labelsize=9)

    for label in ax.get_yticklabels():
        label.set_fontfamily('Arial')

    cbar = ax.collections[0].colorbar
    cbar.ax.set_ylabel('log2FC', fontsize=9, fontfamily='Arial')
    cbar.ax.tick_params(labelsize=8)
    for label in cbar.ax.get_yticklabels():
        label.set_fontfamily('Arial')

    plt.tight_layout()

    out_png = os.path.join(plots_dir, f"mcPFA_heatmap_keymetabolites_{tissue}.png")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"mcPFA heatmap (key metabolites) saved: {out_png}")

    csv_path = os.path.join(output_dir, f"mcPFA_keymetabolites_{tissue}.csv")
    heatmap_df.to_csv(csv_path)
    logging.info(f"Filtered mcPFA data (key metabolites) saved: {csv_path}")
