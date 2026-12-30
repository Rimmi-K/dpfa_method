"""
utils.cross_comparison -- one view over all comparisons of a run.

Per comparison, r-DPFA and mc-DPFA list the pathways that deviate from the growth background. Across
a set of comparisons of the same organism those lists largely coincide (the same central pathways
reroute whenever the condition changes): what tells the comparisons apart is the SIZE and DIRECTION
of the change in each pathway and which reactions switch on or off. This module puts those three
things side by side (results/Ecoli_Gerosa2015/DPFA_13C_exchange/condition_specificity/SUMMARY.md for
the analysis that led to it; it was made on the earlier runs on the curated graph, now archived):

  rdpfa_ydev_by_pathway        pathway x comparison, r-DPFA's Y_P^dev (pathways significant somewhere)
  mcdpfa_scc_adj_by_pathway    pathway x comparison, median SCC_adj of mc-DPFA's passing pairs (signed)
  on_off_switches              every reaction switched On/Off, in how many comparisons it switches the
                               same way, and whether it is specific (<= max_shared comparisons).
                               On/Off reactions are not informative DRF and are left out of mc-DPFA's
                               turnover, but the switches specific to one comparison are exactly the
                               condition's own entry reactions (uptake, first catabolic steps), so they
                               are reported here as a separate, structural layer. Switches shared by
                               most comparisons mostly reflect the common reference condition or a
                               swap between equivalent routes.

  on_off_pathways_debug        DEBUG ONLY: pathway x comparison, the On/Off reactions of each pathway
                               (N_on, N_off, N_act, S_P, ids) and which of them switch that way in
                               this comparison only. No score, ranking or selection reads it.

The builders take {label: DataFrame} dicts of the per-comparison tables analysis.py already writes
(rdpfa_summary_full_<tissue>.csv, mcdpfa_full_<tissue>.csv, drf_<tissue>.csv).
"""

import logging
import os
from typing import Dict, List, Optional

import pandas as pd

ON_OFF = ("On", "Off")


def comparison_labels(tissues: List[str]) -> Dict[str, str]:
    """Tissue names without their common prefix ('Ecoli_Gerosa2015_Acetate' -> 'Acetate')."""
    if len(tissues) < 2:
        return {t: t for t in tissues}
    prefix = os.path.commonprefix(tissues)
    prefix = prefix[: prefix.rfind("_") + 1] if "_" in prefix else ""
    return {t: t[len(prefix):] or t for t in tissues}


def build_ydev_map(ydev_tables: Dict[str, pd.DataFrame]):
    """(Y_dev, selected) pathway x comparison tables; pathways selected in >= 1 comparison,
    ordered by their largest Y_dev."""
    indexed = {k: t.set_index("Pathways") for k, t in ydev_tables.items() if not t.empty}
    y = pd.DataFrame({k: t["Y_dev"] for k, t in indexed.items()})
    s = pd.DataFrame({k: t.get("selected", t["significant"]).astype(bool) for k, t in indexed.items()})
    if y.empty:
        return y, s
    s = s.reindex(y.index).astype("boolean").fillna(False).astype(bool)
    keep = s.any(axis=1)
    y, s = y[keep], s[keep]
    order = y.max(axis=1).sort_values(ascending=False).index
    return y.loc[order], s.loc[order]


def build_scc_map(mcdpfa_tables: Dict[str, pd.DataFrame], min_pairs: int = 2):
    """(median SCC_adj, n passing pairs) pathway x comparison; a cell needs >= min_pairs passing
    graded pairs, a pathway is kept if it has such a cell in >= 1 comparison."""
    med, cnt = {}, {}
    for k, t in mcdpfa_tables.items():
        if t.empty or "passes" not in t.columns:
            continue
        g = t[(t["pair_class"] == "graded") & t["passes"].astype(bool)]
        col = "Pathway Group" if "Pathway Group" in g.columns else "Metabolic Pathways"
        med[k] = g.groupby(col)["SCC_adj"].median()
        cnt[k] = g.groupby(col).size()
    med, cnt = pd.DataFrame(med), pd.DataFrame(cnt).fillna(0).astype(int)
    if med.empty:
        return med, cnt
    med = med.where(cnt >= min_pairs)
    med = med.dropna(how="all")
    order = med.abs().max(axis=1).sort_values(ascending=False).index
    return med.loc[order], cnt.loc[order]


def build_switch_table(drf_tables: Dict[str, pd.DataFrame], max_shared: int = 2) -> pd.DataFrame:
    """One row per (comparison, reaction switched On/Off): how many comparisons switch it the same
    way, and specific = that number <= max_shared."""
    sw = pd.DataFrame({k: t.drop_duplicates("reaction_id").set_index("reaction_id")["DRF_category"]
                       for k, t in drf_tables.items()})
    sw = sw.where(sw.isin(ON_OFF)).dropna(how="all")
    n_same = {k: (sw == k).sum(axis=1) for k in ON_OFF}
    pathways = {}
    for t in drf_tables.values():
        if "Pathways" in t.columns:
            pathways.update(t.drop_duplicates("reaction_id").set_index("reaction_id")["Pathways"].to_dict())
    rows = []
    for comparison in sw.columns:
        for rxn, kind in sw[comparison].dropna().items():
            n = int(n_same[kind][rxn])
            rows.append({"comparison": comparison, "reaction_id": rxn, "switch": kind,
                         "n_comparisons_same_switch": n, "specific": n <= max_shared,
                         "Pathways": pathways.get(rxn, "")})
    out = pd.DataFrame(rows, columns=["comparison", "reaction_id", "switch", "n_comparisons_same_switch",
                                      "specific", "Pathways"])
    return out.sort_values(["comparison", "n_comparisons_same_switch", "Pathways", "reaction_id"]).reset_index(drop=True)


def build_onoff_pathway_debug(debug_tables: Dict[str, pd.DataFrame], switch_table: pd.DataFrame) -> pd.DataFrame:
    """DEBUG ONLY. The per-comparison rdpfa.pathway_ydev.pathway_onoff_debug tables stacked
    (pathway x comparison, pathways with at least one On/Off reaction) plus unique_ids /
    unique_to_one_comparison: the pathway's On/Off reactions that switch the same way in no
    other comparison (n_comparisons_same_switch == 1 in build_switch_table)."""
    columns = ["comparison", "Pathways", "N_on", "N_off", "N_act", "S_P", "on_ids", "off_ids",
               "unique_ids", "n_unique", "unique_to_one_comparison"]
    unique = {}
    if switch_table is not None and not switch_table.empty:
        one = switch_table[switch_table["n_comparisons_same_switch"] == 1]
        unique = {c: set(g["reaction_id"]) for c, g in one.groupby("comparison")}
    rows = []
    for comparison, t in debug_tables.items():
        for r in t.itertuples(index=False):
            if not (r.N_on or r.N_off):
                continue
            ids = [x for col in (r.on_ids, r.off_ids) if isinstance(col, str) for x in col.split(";") if x]
            u = sorted(set(ids) & unique.get(comparison, set()))
            rows.append({"comparison": comparison, "Pathways": r.Pathways, "N_on": r.N_on, "N_off": r.N_off,
                         "N_act": r.N_act, "S_P": r.S_P, "on_ids": r.on_ids, "off_ids": r.off_ids,
                         "unique_ids": ";".join(u), "n_unique": len(u), "unique_to_one_comparison": bool(u)})
    return pd.DataFrame(rows, columns=columns)


def _heatmap(values: pd.DataFrame, path: str, title: str, label: str, annot, cmap: str, center, vlim):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(1.15 * values.shape[1] + 4.4, 0.36 * values.shape[0] + 1.9))
    sns.heatmap(values, cmap=cmap, center=center, vmin=vlim[0], vmax=vlim[1], annot=annot, fmt="",
                annot_kws={"size": 9}, linewidths=0.4, linecolor="#c9c8c2",
                cbar_kws={"label": label, "shrink": 0.7}, ax=ax)
    ax.grid(False)
    ax.set_title(title, fontsize=11.5, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=10.5, rotation=0)
    ax.tick_params(axis="y", labelsize=10, rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summarize_across_comparisons(
    tissue_configs: List[dict],
    output_dir: str,
    ydev_threshold: float = 1.0,
    max_shared_switches: int = 2,
    min_pairs: int = 2,
) -> Optional[str]:
    """Read every comparison's tables from <output_dir of the tissue>/supplementary/ and write the
    three cross-comparison views to <output_dir>/cross_comparison/. Needs >= 2 comparisons."""
    tissues = [c["tissue"] for c in tissue_configs if c.get("output_dir")]
    if len(tissues) < 2:
        logging.info("[cross-comparison] fewer than two comparisons -- nothing to summarise")
        return None
    labels = comparison_labels(tissues)
    ydev, mcd, drf, onoff = {}, {}, {}, {}
    for cfg in tissue_configs:
        tissue, sup = cfg["tissue"], os.path.join(cfg.get("output_dir") or "", "supplementary")
        for store, name in ((ydev, "rdpfa_summary_full"), (mcd, "mcdpfa_full"), (drf, "drf"), (onoff, "onoff_debug")):
            path = os.path.join(sup, f"{name}_{tissue}.csv")
            if name == "mcdpfa_full":
                from ..mcdpfa.core import SELECTION_VERSION
                versioned = os.path.join(cfg["output_dir"], SELECTION_VERSION, f"{name}_{tissue}.csv")
                if os.path.exists(versioned):
                    path = versioned
            if os.path.exists(path):
                store[labels[tissue]] = pd.read_csv(path)
    out = os.path.join(output_dir, "cross_comparison")
    os.makedirs(out, exist_ok=True)

    if len(ydev) >= 2:
        y, sig = build_ydev_map(ydev)
        if not y.empty:
            y.to_csv(os.path.join(out, "rdpfa_ydev_by_pathway.csv"))
            sig.to_csv(os.path.join(out, "rdpfa_ydev_significant_by_pathway.csv"))
            txt = y.apply(lambda col: col.map(lambda v: "" if pd.isna(v) else f"{v:.1f}"))
            annot = txt.where(~sig, txt + " *")
            _heatmap(y, os.path.join(out, "rdpfa_ydev_by_pathway.png"),
                     f"r-DPFA: Y_dev per pathway and comparison (* = selected, Y_dev >= {ydev_threshold:g})",
                     "Y_dev", annot, "Reds", None, (0, None))
    if len(mcd) >= 2:
        med, cnt = build_scc_map(mcd, min_pairs=min_pairs)
        if not med.empty:
            med.to_csv(os.path.join(out, "mcdpfa_scc_adj_by_pathway.csv"))
            cnt.to_csv(os.path.join(out, "mcdpfa_passing_pairs_by_pathway.csv"))
            annot = med.apply(lambda col: col.map(lambda v: "" if pd.isna(v) else f"{v:.2f}"))
            _heatmap(med, os.path.join(out, "mcdpfa_scc_adj_by_pathway.png"),
                     f"mc-DPFA: median $C_{{m,P}}^{{\\mathrm{{adj}}}}$ of the passing pairs per pathway and comparison (>= {min_pairs} pairs)",
                     r"Median $C_{m,P}^{\mathrm{adj}}$", annot, "coolwarm", 0, (-1, 1))
    if len(drf) >= 2:
        sw = build_switch_table(drf, max_shared=max_shared_switches)
        sw.to_csv(os.path.join(out, "on_off_switches.csv"), index=False)
        sw[sw["specific"]].to_csv(os.path.join(out, "on_off_switches_specific.csv"), index=False)
        if onoff:
            # debugging table only -- not read by any score, ranking or selection
            build_onoff_pathway_debug(onoff, sw).to_csv(os.path.join(out, "on_off_pathways_debug.csv"), index=False)
        logging.info(f"[cross-comparison] On/Off switches: {len(sw)}, specific to <= {max_shared_switches} "
                     f"comparisons: {int(sw['specific'].sum())}")
    logging.info(f"[cross-comparison] written to {out}")
    return out
