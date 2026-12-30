"""
rdpfa.pathway_throughput -- the second DPFA score: centred pathway throughput.

Stands next to Y_P^dev (rdpfa.pathway_ydev); the two are computed and saved independently and
neither reads the other. Y_P^dev asks how the reactions of a pathway are re-arranged relative
to the comparison's background; the throughput asks whether the pathway as a whole carries more
or less flux than the background predicts.

For each pathway P (the same universe as Y_P^dev: |R(P)| >= min_reactions annotated reactions in the models,
the config's pathway_filter applied):

    F_P^(g)  = sum of |v_r^(g)| over ALL reactions of the pathway, On / Off included -- a pathway
               that is switched on or off as a whole is exactly what this score is for
    rho~     = (1 + C~) / (1 - C~), C~ = the signed background of the DRF table
               (utils.flux_utils.signed_background) -- the working variant of the background

Two forms, both computed:

    (1) relative   Lambda_P = (F_P^exp - rho~ F_P^ctrl) / (F_P^exp + rho~ F_P^ctrl)
    (2) absolute   Delta_F_P = F_P^exp - rho~ F_P^ctrl               (flux units)
        reference  Delta_s_P = s_P^exp - s_P^ctrl, s_P^(g) = F_P^(g) / sum of F^(g) over the ranked
                   pathways: the change of the pathway's share of the total flux, in which the
                   scaling of the network cancels by itself (no background needed)

so Lambda_P = Delta_F_P / (F_P^exp + rho~ F_P^ctrl). A pathway with F_P^exp + rho~ F_P^ctrl <
epsilon is inactive and left out of the table. F_P^ctrl = 0 with F_P^exp > 0 gives Lambda_P = +1
(rho_P = inf, L_P NaN). Lambda_P = 0 and Delta_F_P = 0 when rho_P = F_P^exp / F_P^ctrl = rho~, and
for a pathway with flux in both conditions Lambda_P = tanh(ln2 / 2 * (L_P - log2 rho~)).
L_P = log2(F_P^exp / F_P^ctrl), the raw shift, is kept as it is.

Rankings: Lambda_P by |Lambda_P| descending (the order of the table; ties by |L_P| descending,
NaN last, then by name), Delta_F_P by |Delta_F_P| descending (rank_Delta_F). There are no
significance thresholds yet (working_values.T_L is None, to be fixed by sweep): "significant" is
empty and every ranked pathway is paged, n_max (working_values.N_MAX) per page -- "page" in the
|Lambda_P| order, "page_Delta_F" in the |Delta_F_P| order. With lambda_threshold, significant =
|Lambda_P| >= lambda_threshold and only those pathways get a "page"; page_Delta_F has no
threshold either way.
"""

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .pathway_ydev import EPSILON_DEFAULT, _log2_ratio, _pathway_groups
from ..working_values import N_MAX, T_L

LAMBDA_THRESHOLD_DEFAULT = T_L

THROUGHPUT_COLUMNS = [
    "Pathways", "Lambda_P", "abs_Lambda_P", "Delta_F", "abs_Delta_F", "Delta_s",
    "rho_P", "rho_tilde", "significant", "page", "rank_Delta_F", "page_Delta_F",
    "n_reactions", "n_reactions_graph", "n_active", "n_on", "n_off",
    "flux_control", "flux_experimental", "flux_difference", "L_P", "abs_L_P",
    "C_tilde", "background_negligible",
]


def background_ratio(c_tilde: float) -> float:
    """rho~ = (1 + C~) / (1 - C~); 1 (no background shift) when C~ is NaN, i.e. the comparison
    has no changed continuous reaction."""
    if c_tilde is None or pd.isna(c_tilde):
        return 1.0
    return float((1.0 + c_tilde) / (1.0 - c_tilde))


def centred_throughput(f_exp: float, f_ctrl: float, rho_tilde: float) -> float:
    """Lambda_P of one pathway from its total fluxes (0 when both are 0)."""
    denominator = f_exp + rho_tilde * f_ctrl
    return (f_exp - rho_tilde * f_ctrl) / denominator if denominator > 0 else 0.0


def compute_pathway_throughput(
    drf_df: pd.DataFrame,
    pathway_db,
    pathway_merging: Optional[Dict[str, List[str]]] = None,
    min_reactions: int = 3,
    lambda_threshold: Optional[float] = LAMBDA_THRESHOLD_DEFAULT,
    epsilon: float = EPSILON_DEFAULT,
    excluded_pathways: Optional[List[str]] = None,
    allowed_pathways: Optional[List[str]] = None,
    n_max: int = N_MAX,
    rho_tilde: Optional[float] = None,
) -> pd.DataFrame:
    """
    Lambda_P table, one row per pathway with >= min_reactions annotated reactions, sorted by
    |Lambda_P| (see module docstring). drf_df needs reaction_id, Pathways ("; "-joined),
    DRF_category, flux_control, flux_experimental and C_tilde (analysis.py's merged_df).
    rho_tilde overrides the background ratio taken from the table's C_tilde (for comparing
    backgrounds; the pipeline does not pass it).
    """
    if drf_df.empty or "Pathways" not in drf_df.columns:
        return pd.DataFrame(columns=THROUGHPUT_COLUMNS)

    def _constant(column, default):
        values = drf_df[column].dropna() if column in drf_df.columns else pd.Series(dtype=float)
        return values.iloc[0] if not values.empty else default

    c_tilde = float(_constant("C_tilde", float("nan")))
    negligible = bool(_constant("background_negligible", False))
    if rho_tilde is None:
        if "C_tilde" not in drf_df.columns:
            raise ValueError("drf_df has no C_tilde column: it was written before the signed deviation "
                             "(2026-10-07); rebuild it with utils.flux_utils.create_DRF")
        rho_tilde = background_ratio(c_tilde)

    rows = []
    for pathway, annotated, g in _pathway_groups(drf_df, pathway_db, pathway_merging, min_reactions,
                                                 excluded_pathways, allowed_pathways):
        cat = g["DRF_category"]
        f_ctrl = float(g["flux_control"].abs().sum())
        f_exp = float(g["flux_experimental"].abs().sum())
        if f_exp + rho_tilde * f_ctrl < epsilon:
            continue                      # inactive pathway
        lam = centred_throughput(f_exp, f_ctrl, rho_tilde)
        rho_p = f_exp / f_ctrl if f_ctrl > 0 else float("inf")
        l_p = _log2_ratio(f_exp, f_ctrl, epsilon)
        rows.append({
            "Pathways": pathway,
            "Lambda_P": lam,
            "abs_Lambda_P": abs(lam),
            "Delta_F": f_exp - rho_tilde * f_ctrl,
            "abs_Delta_F": abs(f_exp - rho_tilde * f_ctrl),
            "rho_P": rho_p,
            "rho_tilde": rho_tilde,
            "n_reactions": int(g["reaction_id"].nunique()),
            "n_reactions_graph": len(annotated),
            "n_active": int(((g["flux_control"].abs() >= epsilon) | (g["flux_experimental"].abs() >= epsilon)).sum()),
            "n_on": int((cat == "On").sum()),
            "n_off": int((cat == "Off").sum()),
            "flux_control": f_ctrl,
            "flux_experimental": f_exp,
            "flux_difference": f_exp - f_ctrl,
            "L_P": l_p,
            "abs_L_P": abs(l_p),
            "C_tilde": c_tilde,
            "background_negligible": negligible,
        })
    table = pd.DataFrame(rows, columns=[c for c in THROUGHPUT_COLUMNS
                                        if c not in ("significant", "page", "Delta_s", "rank_Delta_F", "page_Delta_F")])
    if table.empty:
        return pd.DataFrame(columns=THROUGHPUT_COLUMNS)
    total_ctrl, total_exp = table["flux_control"].sum(), table["flux_experimental"].sum()
    table["Delta_s"] = ((table["flux_experimental"] / total_exp if total_exp > 0 else 0.0)
                        - (table["flux_control"] / total_ctrl if total_ctrl > 0 else 0.0))
    table["_abs_L"] = table["abs_L_P"].fillna(-1.0)
    table = (table.sort_values(["abs_Lambda_P", "_abs_L", "Pathways"], ascending=[False, False, True])
             .drop(columns="_abs_L").reset_index(drop=True))
    if lambda_threshold is None:
        table["significant"] = pd.array([pd.NA] * len(table), dtype="boolean")
        paged = pd.Series(True, index=table.index)
    else:
        table["significant"] = (table["abs_Lambda_P"] >= lambda_threshold).astype("boolean")
        paged = table["significant"].astype(bool)
    rank = paged.cumsum() - 1
    table["page"] = (rank // max(int(n_max), 1) + 1).where(paged).astype("Int64")
    order = table.sort_values(["abs_Delta_F", "Pathways"], ascending=[False, True]).index
    table.loc[order, "rank_Delta_F"] = np.arange(1, len(table) + 1)
    table["rank_Delta_F"] = table["rank_Delta_F"].astype(int)
    table["page_Delta_F"] = ((table["rank_Delta_F"] - 1) // max(int(n_max), 1) + 1).astype("Int64")
    return table[THROUGHPUT_COLUMNS]


def throughput_pages(table: pd.DataFrame, n_max: int = N_MAX, by: str = "Lambda_P") -> List[List[str]]:
    """The paged pathways of a throughput table, n_max per page. by="Lambda_P": the |Lambda_P|
    order -- every ranked pathway while there is no threshold, the significant ones once there
    is. by="Delta_F": every pathway in the |Delta_F_P| order."""
    if table.empty:
        return []
    if by == "Delta_F":
        pathways = table.sort_values("rank_Delta_F")["Pathways"].tolist()
    else:
        pathways = table.loc[table["page"].notna(), "Pathways"].tolist()
    size = max(int(n_max), 1)
    return [pathways[i:i + size] for i in range(0, len(pathways), size)]


def save_pathway_scores(table: pd.DataFrame, output_dir: str, tissue: str) -> str:
    """
    Write one score's folder (dpfa_remodeling/<case>/ for Y_P^dev, dpfa_throughput/<case>/ for
    Lambda_P; the same files in both): pathway_scores_<tissue>.csv with every ranked pathway and
    pathway_scores_selected_<tissue>.csv with the paged ones. The page charts go to plots/ of the
    same folder (rdpfa.plots.plot_ydev_pages / plot_throughput_pages with file_stem
    "pathway_scores").
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"pathway_scores_{tissue}.csv")
    table.to_csv(path, index=False)
    selected = table[table["page"].notna()] if not table.empty else table
    selected.to_csv(os.path.join(output_dir, f"pathway_scores_selected_{tissue}.csv"), index=False)
    logging.info(f"[{tissue}] {len(table)} pathways ranked, {len(selected)} paged -> {path}")
    return path
