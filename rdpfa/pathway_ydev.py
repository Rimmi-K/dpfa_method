"""Rank pathways by background-adjusted reaction changes and reversals."""

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .plots import _explode_pathways
from ..utils.flux_utils import DRF_CONTINUOUS_INFORMATIVE_CATEGORIES, DRF_INFORMATIVE_CLASSES
from ..working_values import N_SMALL_DRF, T_Y

YDEV_THRESHOLD_DEFAULT = T_Y
EPSILON_DEFAULT = 1e-6
EXPECTED = ("Expected Increased", "Expected Decreased")

YDEV_COLUMNS = [
    "Pathways", "Y_dev", "D_dev", "n_reversed", "significant", "page",
    "n_reactions", "n_reactions_graph", "n_active", "n_counter", "n_major", "n_minor",
    "n_expected", "n_on", "n_off", "n_unchanged", "n_inactive",
    "flux_control", "flux_experimental", "flux_difference", "L_P", "abs_L_P",
    "C_tilde", "background_negligible",
]
ONOFF_DEBUG_COLUMNS = ["Pathways", "N_on", "N_off", "N_act", "S_P", "on_ids", "off_ids"]
SEGMENT_COLUMNS = ["Pathways", "DRF_class", "n", "sum_u", "reaction_ids", "u_values"]


def _log2_ratio(t_a: float, t_b: float, epsilon: float = EPSILON_DEFAULT) -> float:
    """log2(max(t_a, epsilon) / t_b), or NaN if t_b < epsilon (no control-side flux)."""
    if t_b is None or pd.isna(t_b) or t_b < epsilon:
        return float("nan")
    return float(np.log2(max(t_a, epsilon) / t_b))


def _pathway_groups(drf_df, pathway_db, pathway_merging, min_reactions, excluded_pathways, allowed_pathways):
    """Yield (pathway, annotated reaction ids, the pathway's rows of drf_df) for every ranked pathway.
    drf_df holds every reaction of the two models (active or not), so its rows of the pathway are
    the pathway's reactions present in the models; min_reactions is applied to them, not to the
    graph's annotation (since 2026-10-23)."""
    excluded = set(excluded_pathways or [])
    allowed = set(allowed_pathways) if allowed_pathways is not None else None
    if drf_df.empty or "Pathways" not in drf_df.columns:
        return
    for pathway, group in _explode_pathways(drf_df).groupby("Pathways", sort=True):
        if pathway in excluded or (allowed is not None and pathway not in allowed):
            continue
        annotated = set(pathway_db.get_reactions_for_pathway_group(pathway, pathway_merging))
        in_models = group[group["reaction_id"].isin(annotated)]
        if in_models["reaction_id"].nunique() < min_reactions:
            continue
        yield pathway, annotated, in_models


def _contribution(g: pd.DataFrame) -> pd.Series:
    """u_r of the rows of g: |C_adj| for Counter / Major / Minor, 1 for Reversed, 0 otherwise."""
    cat = g["DRF_category"]
    u = pd.Series(0.0, index=g.index)
    cont = cat.isin(DRF_CONTINUOUS_INFORMATIVE_CATEGORIES)
    u[cont] = g.loc[cont, "C_adj"].astype(float).abs()
    u[cat == "Reversed"] = 1.0
    if cont.any() and u[cont].isna().any():
        raise ValueError("a Counter / Major / Minor reaction has no C_adj")
    if "u_r" in g.columns:
        assert np.allclose(u, g["u_r"].astype(float)), "u_r of the DRF table disagrees with |C_adj| / the classes"
    return u


def compute_pathway_ydev(
    drf_df: pd.DataFrame,
    pathway_db,
    pathway_merging: Optional[Dict[str, List[str]]] = None,
    min_reactions: int = 3,
    ydev_threshold: float = YDEV_THRESHOLD_DEFAULT,
    epsilon: float = EPSILON_DEFAULT,
    excluded_pathways: Optional[List[str]] = None,
    allowed_pathways: Optional[List[str]] = None,
    small_max_drf: int = N_SMALL_DRF,
) -> pd.DataFrame:
    """
    Y_P^dev table, one row per pathway with >= min_reactions annotated reactions, sorted by the
    r-DPFA ranking (see module docstring). drf_df needs reaction_id, Pathways ("; "-joined),
    DRF_category, C_adj, flux_control, flux_experimental (analysis.py's merged_df); C_tilde and
    background_negligible are copied to the table when present.
    excluded_pathways / allowed_pathways are the config's pathway_filter (blacklist / whitelist):
    a blacklisted pathway (e.g. exchange and porin transport, which carry no pathway-level
    information) or one outside the whitelist is left out of the table entirely.
    """
    if drf_df.empty or "Pathways" not in drf_df.columns:
        return pd.DataFrame(columns=YDEV_COLUMNS)
    if "C_adj" not in drf_df.columns:
        raise ValueError("drf_df has no C_adj column: it was written before the signed deviation "
                         "(2026-10-07); rebuild it with utils.flux_utils.create_DRF")

    def _constant(column, default):
        values = drf_df[column].dropna() if column in drf_df.columns else pd.Series(dtype=float)
        return values.iloc[0] if not values.empty else default

    c_tilde = float(_constant("C_tilde", float("nan")))
    negligible = bool(_constant("background_negligible", False))

    rows = []
    for pathway, annotated, g in _pathway_groups(drf_df, pathway_db, pathway_merging, min_reactions,
                                                 excluded_pathways, allowed_pathways):
        cat = g["DRF_category"]
        u = _contribution(g)
        n_rev = int((cat == "Reversed").sum())
        d_dev = float(u[cat != "Reversed"].sum())
        t_b = float(g["flux_control"].abs().sum())
        t_a = float(g["flux_experimental"].abs().sum())
        l_p = _log2_ratio(t_a, t_b, epsilon)
        rows.append({
            "Pathways": pathway,
            "Y_dev": d_dev + n_rev,
            "D_dev": d_dev,
            "n_reversed": n_rev,
            "n_reactions": int(g["reaction_id"].nunique()),
            "n_reactions_graph": len(annotated),
            "n_active": int(((g["flux_control"].abs() >= epsilon) | (g["flux_experimental"].abs() >= epsilon)).sum()),
            "n_counter": int(cat.str.startswith("Counter").sum()),
            "n_major": int(cat.str.startswith("Major").sum()),
            "n_minor": int(cat.str.startswith("Minor").sum()),
            "n_expected": int(cat.isin(EXPECTED).sum()),
            "n_on": int((cat == "On").sum()),
            "n_off": int((cat == "Off").sum()),
            "n_unchanged": int((cat == "Unchanged").sum()),
            "n_inactive": int((cat == "Inactive").sum()),
            "flux_control": t_b,
            "flux_experimental": t_a,
            "flux_difference": t_a - t_b,
            "L_P": l_p,
            "abs_L_P": abs(l_p),
            "C_tilde": c_tilde,
            "background_negligible": negligible,
        })
    table = pd.DataFrame(rows, columns=[c for c in YDEV_COLUMNS if c not in ("significant", "page")])
    if table.empty:
        return pd.DataFrame(columns=YDEV_COLUMNS)
    table["significant"] = table["Y_dev"] >= ydev_threshold
    table["_abs_L"] = table["abs_L_P"].fillna(-1.0)
    table = (table.sort_values(["Y_dev", "_abs_L", "Pathways"], ascending=[False, False, True])
             .drop(columns="_abs_L").reset_index(drop=True))
    page_of = {p: k for k, page in enumerate(pathway_pages(table, small_max_drf=small_max_drf), start=1) for p in page}
    table["page"] = table["Pathways"].map(page_of).astype("Int64")
    return table[YDEV_COLUMNS]


def annotate_pathway_selection(table: pd.DataFrame, segments: pd.DataFrame,
                               top_k: Optional[int] = None) -> pd.DataFrame:
    """Mark informative sets covered by a single pathway with strictly higher Y_dev."""
    ranked = table.loc[table["significant"], "Pathways"].tolist()
    scores = table.set_index("Pathways")["Y_dev"]
    reaction_sets = {
        pathway: set(";".join(rows["reaction_ids"]).split(";")) - {""}
        for pathway, rows in segments[segments["Pathways"].isin(ranked)].groupby("Pathways")
    }
    covered_by = {}
    by_score = sorted(ranked, key=scores.__getitem__, reverse=True)
    for pathway in ranked:
        reactions = reaction_sets.get(pathway, set())
        covering = next((p for p in by_score if scores[p] > scores[pathway]
                         and reactions <= reaction_sets.get(p, set())), None)
        if covering is not None:
            covered_by[pathway] = covering

    selected = ranked[:top_k]
    result = table.assign(selected=table["Pathways"].isin(selected), covered_by=table["Pathways"].map(covered_by))
    pages = pathway_pages(result, selected)
    page_of = {pathway: k for k, page in enumerate(pages, start=1) for pathway in page}
    result["page"] = result["Pathways"].map(page_of).astype("Int64")
    return result


def pathway_pages(table: pd.DataFrame, pathways: Optional[List[str]] = None,
                  small_max_drf: int = N_SMALL_DRF) -> List[List[str]]:
    """The significant pathways of a Y_dev table on (at most) two pages, each in ranking order and
    of any length: first the pathways with more than small_max_drf informative reactions
    (n_reversed + n_counter + n_major + n_minor), then the pathways with at most that many. An
    empty page is left out. `pathways` restricts and orders them explicitly (e.g. after a top_k trim)."""
    if table.empty:
        return [list(pathways)] if pathways else []
    if pathways is None:
        flag = "selected" if "selected" in table else "significant"
        pathways = table.loc[table[flag].astype(bool), "Pathways"].tolist()
    n_drf = table.set_index("Pathways")[["n_reversed", "n_counter", "n_major", "n_minor"]].sum(axis=1)
    large = [p for p in pathways if n_drf.get(p, 0) > small_max_drf]
    small = [p for p in pathways if n_drf.get(p, 0) <= small_max_drf]
    return [page for page in (large, small) if page]


def pathway_onoff_debug(
    drf_df: pd.DataFrame,
    pathway_db,
    pathway_merging: Optional[Dict[str, List[str]]] = None,
    min_reactions: int = 3,
    epsilon: float = EPSILON_DEFAULT,
    excluded_pathways: Optional[List[str]] = None,
    allowed_pathways: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    DEBUG ONLY -- the On/Off reactions of every ranked pathway: N_on, N_off, N_act (reactions
    active in at least one condition), S_P = (N_on + N_off) / N_act and the reaction ids. Not read
    by any score, ranking or selection. utils.cross_comparison adds, over a run with several
    comparisons, which of these switches occur in one comparison only.
    """
    rows = []
    for pathway, _, g in _pathway_groups(drf_df, pathway_db, pathway_merging, min_reactions,
                                         excluded_pathways, allowed_pathways):
        on = sorted(g.loc[g["DRF_category"] == "On", "reaction_id"])
        off = sorted(g.loc[g["DRF_category"] == "Off", "reaction_id"])
        n_act = int(((g["flux_control"].abs() >= epsilon) | (g["flux_experimental"].abs() >= epsilon)).sum())
        rows.append({"Pathways": pathway, "N_on": len(on), "N_off": len(off), "N_act": n_act,
                     "S_P": (len(on) + len(off)) / n_act if n_act else float("nan"),
                     "on_ids": ";".join(on), "off_ids": ";".join(off)})
    return pd.DataFrame(rows, columns=ONOFF_DEBUG_COLUMNS)


def pathway_class_segments(
    drf_df: pd.DataFrame,
    pathway_db,
    pathway_merging: Optional[Dict[str, List[str]]] = None,
    min_reactions: int = 3,
    excluded_pathways: Optional[List[str]] = None,
    allowed_pathways: Optional[List[str]] = None,
    split_direction: bool = False,
) -> pd.DataFrame:
    """
    Y_P^dev split by DRF class: one row per (pathway, class in Reversed / Counter / Major / Minor)
    with the reactions ordered by their contribution u_r (ids and values ";"-joined) and its sum.
    The sums of a pathway add up to its Y_P^dev; this is what the per-page chart draws.

    split_direction=True (the chart) keeps Counter, Major and Minor apart by direction: DRF_class
    is then Reversed or the full DRF category (Counter Increased, ..., Minor Decreased).
    """
    rows = []
    for pathway, _, g in _pathway_groups(drf_df, pathway_db, pathway_merging, min_reactions,
                                         excluded_pathways, allowed_pathways):
        g = g.assign(_u=_contribution(g), _cls=g["DRF_category"].str.split().str[0])
        classes = DRF_INFORMATIVE_CLASSES
        if split_direction:
            g["_cls"] = g["DRF_category"].where(g["_cls"].isin(["Counter", "Major", "Minor"]), g["_cls"])
            classes = ("Reversed", "Counter Increased", "Counter Decreased", "Major Increased",
                       "Major Decreased", "Minor Increased", "Minor Decreased")
        for cls in classes:
            k = g[g["_cls"] == cls].sort_values(["_u", "reaction_id"], ascending=[False, True])
            if k.empty:
                continue
            rows.append({"Pathways": pathway, "DRF_class": cls, "n": len(k), "sum_u": float(k["_u"].sum()),
                         "reaction_ids": ";".join(k["reaction_id"].astype(str)),
                         "u_values": ";".join(f"{v:.4f}" for v in k["_u"])})
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


def save_pathway_ydev(table: pd.DataFrame, output_dir: str, tissue: str, ydev_threshold: float) -> str:
    """Write the full Y_P^dev table (every ranked pathway) as rdpfa_summary_full_<tissue>.csv."""
    path = os.path.join(output_dir, f"rdpfa_summary_full_{tissue}.csv")
    table.to_csv(path, index=False)
    logging.info(f"[{tissue}] Y_P^dev: {len(table)} pathways ranked, "
                 f"{int(table['significant'].sum()) if not table.empty else 0} with Y_dev >= {ydev_threshold} "
                 f"-> {path}")
    return path
