"""
rdpfa.quality_metrics — run-level (not per-pathway) data-quality diagnostics for a
single r-DPFA tissue comparison, saved as their own report (quality_metrics_<tissue>.csv)
rather than attached to rdpfa_summary_<tissue>.csv: unlike f_P/n_drf/abs_flux_diff,
none of these vary per pathway.

R_active is every row of merged_df/drf_df that carries nonzero flux in control or
experimental (analysis.py passes only those rows; since 2026-10-23 drf_df also holds the
reactions inactive in both models). For r in R_active:

    n_r     -- number of *non-overview* KEGG pathways r is annotated to, from
               dpfa.subsystem_matrix's independent kegg_pathways/ graph (see
               subsystem_matrix.pipeline.build_kegg_pathway_graph -- that graph
               already excludes br08901's "Global and overview maps" domain), NOT
               the model's single subsystem label used everywhere else in r-DPFA.
    D_r     -- 1 if DRF_category is one of utils.flux_utils.DRF_SIGNIFICANT_CATEGORIES
               (the informative set: Reversed and Counter, Major, Minor Increased/Decreased)
               else 0 -- i.e. excluding On, Off, Unchanged, the Expected categories, and
               (defensively) Inactive, see utils.flux_utils
    delta_r -- ||v_r^experimental| - |v_r^control||, absolute shift in absolute flux

Coverage (does r have a metabolic-pathway annotation at all, from the *subsystem*
graph -- the "Pathways" column, "Unknown" sentinel from analysis.py's
_get_pathways_for_rxn):

    q_cover     = |{r in R_active: covered(r)}| / |R_active|
    q_cover_drf = |{r in R_active ∩ DRF: covered(r)}| / |R_active ∩ DRF|

Structural overlap (does r have multiple *KEGG-mapping* pathway annotations --
independent of the subsystem graph's coverage):

    q_struct = |{r in R_active: n_r > 1}| / |R_active|
    q_DRF    = sum_r D_r * I(n_r>1) / sum_r D_r
    q_delta  = sum_r delta_r * I(n_r>1) / sum_r delta_r

q_struct answers "how much of the active reactome is shared across multiple KEGG
pathways" (a static, data-driven property of the annotation); q_DRF/q_delta answer
"how much of the observed differential-regulation *signal* (by reaction count, and
by flux-shift magnitude) rides on those shared reactions" -- high q_DRF/q_delta with
low q_struct would mean overlap is rare but concentrated in exactly the reactions
driving the comparison's biggest changes, worth flagging before trusting per-pathway
attribution.

Sensitivity analysis: rank^unique(P) vs rank^all(P)
----------------------------------------------------
The run-level metrics above quantify HOW MUCH signal rides on shared (n_r > 1)
reactions. The functions below answer the sharper, per-pathway follow-up: if those
shared reactions were dropped entirely, would the pathway ranking that
rank_pathways_lexicographic (rdpfa.plots) produces -- rank^all(P) -- still look the
same?

    rank_pathways_unique_only()  -- Step 1: recompute the same lexicographic ranking
                                     over U(P) = {r in R(P): n_r == 1} only, giving a
                                     second, self-contained list rank^unique(P).
    compare_pathway_rankings()   -- Step 2: rho_spearman (global agreement), J_k
                                     (top-k set overlap), and d_P (per-pathway rank
                                     shift) between rank^all(P) and rank^unique(P).

Shared (n_r > 1) reactions are never dropped from the reaction-level r-DPFA table --
they're just excluded from this one pathway-summary recomputation, same as q_struct/
q_DRF/q_delta above only ever *read* n_r, never filter on it in place.
"""

import os
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from .plots import _explode_pathways
from ..utils.flux_utils import DRF_SIGNIFICANT_CATEGORIES


def load_kegg_pathway_counts(kegg_pathways_dir: str) -> Dict[str, int]:
    """
    reaction_id -> n_r, from <kegg_pathways_dir>/{nodes,edges}.csv (the curated copy,
    written by `python -m dpfa.subsystem_matrix` alongside the main subsystem graph --
    see subsystem_matrix/__main__.py). Reactions absent from the graph, or present but
    with zero kegg_pathway edges, don't appear in the returned dict (treat with
    .get(rxn_id, 0)). Returns {} (with a warning) if the graph doesn't exist -- e.g.
    xref.db/reaction.txt weren't available when the graph was built -- so q_struct/
    q_DRF/q_delta all come out 0.0 rather than raising.
    """
    nodes_path = os.path.join(kegg_pathways_dir, "nodes.csv")
    edges_path = os.path.join(kegg_pathways_dir, "edges.csv")
    if not os.path.exists(nodes_path) or not os.path.exists(edges_path):
        logging.warning(
            f"KEGG-mapping pathway graph not found at {kegg_pathways_dir} -- "
            "q_struct/q_DRF/q_delta will be 0.0 (run `python -m dpfa.subsystem_matrix` "
            "with xref_db_path/reaction_txt_path configured to enable them)"
        )
        return {}

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    edges = pd.read_csv(edges_path, dtype=str).fillna("")

    kegg_pathway_ids = set(nodes.loc[nodes["type"] == "kegg_pathway", "id"])
    part_of = edges[(edges["relation"] == "PART_OF") & edges["target"].isin(kegg_pathway_ids)]
    return part_of.groupby("source").size().to_dict()


def compute_quality_metrics(df: pd.DataFrame, kegg_pathway_counts: Dict[str, int]) -> Dict[str, float]:
    """
    Compute q_cover, q_cover_drf, q_struct, q_DRF, q_delta (see module docstring) plus
    the supporting counts/sums each ratio is built from, for one tissue comparison.
    df is R_active (merged_df/drf_df, one row per active reaction) -- NOT exploded by
    pathway, since none of these metrics are per-pathway. Every ratio is 0.0 if its
    denominator is empty/zero; missing columns are treated the same way (rather than
    raising), so this is safe to call even if upstream steps were skipped.
    """
    metrics = {
        "n_active": 0,
        "q_cover": 0.0,
        "q_cover_drf": 0.0,
        "q_struct": 0.0,
        "q_DRF": 0.0,
        "q_delta": 0.0,
        "n_drf": 0,
        "n_multi_annotated": 0,
        "n_drf_multi_annotated": 0,
        "sum_delta": 0.0,
        "sum_delta_multi_annotated": 0.0,
    }
    if df.empty:
        return metrics

    n_active = len(df)
    metrics["n_active"] = n_active

    if "Pathways" in df.columns:
        covered = df["Pathways"] != "Unknown"
        metrics["q_cover"] = float(covered.sum()) / n_active
    else:
        covered = pd.Series(False, index=df.index)

    if "DRF_category" in df.columns:
        drf_mask = df["DRF_category"].isin(DRF_SIGNIFICANT_CATEGORIES)
    else:
        drf_mask = pd.Series(False, index=df.index)
    n_drf = int(drf_mask.sum())
    metrics["n_drf"] = n_drf
    if n_drf and "Pathways" in df.columns:
        metrics["q_cover_drf"] = float((covered & drf_mask).sum()) / n_drf

    if "reaction_id" in df.columns:
        n_r = df["reaction_id"].map(kegg_pathway_counts).fillna(0).astype(int)
    else:
        n_r = pd.Series(0, index=df.index)
    multi_mask = n_r > 1
    n_multi = int(multi_mask.sum())
    metrics["n_multi_annotated"] = n_multi
    metrics["q_struct"] = float(n_multi) / n_active

    n_drf_multi = int((drf_mask & multi_mask).sum())
    metrics["n_drf_multi_annotated"] = n_drf_multi
    if n_drf:
        metrics["q_DRF"] = float(n_drf_multi) / n_drf

    if {"flux_control", "flux_experimental"}.issubset(df.columns):
        delta = (df["flux_experimental"].abs() - df["flux_control"].abs()).abs()
        sum_delta = float(delta.sum())
        sum_delta_multi = float(delta[multi_mask].sum())
        metrics["sum_delta"] = sum_delta
        metrics["sum_delta_multi_annotated"] = sum_delta_multi
        if sum_delta > 0:
            metrics["q_delta"] = sum_delta_multi / sum_delta

    return metrics


def save_quality_metrics(metrics: Dict[str, float], output_dir: str, tissue: str) -> pd.DataFrame:
    """Write metrics as a single-row CSV: quality_metrics_<tissue>.csv."""
    os.makedirs(output_dir, exist_ok=True)
    row = {"tissue": tissue, **metrics}
    out_df = pd.DataFrame([row])
    out_path = os.path.join(output_dir, f"quality_metrics_{tissue}.csv")
    out_df.to_csv(out_path, index=False)
    logging.info(
        f"[{tissue}] Quality metrics: q_cover={metrics['q_cover']:.3f}, "
        f"q_cover_drf={metrics['q_cover_drf']:.3f}, q_struct={metrics['q_struct']:.3f}, "
        f"q_DRF={metrics['q_DRF']:.3f}, q_delta={metrics['q_delta']:.3f} -> {out_path}"
    )
    return out_df


def aggregate_quality_metrics(tissue_configs: List[dict], output_dir: str) -> pd.DataFrame:
    """
    Collect every tissue's own quality_metrics_<tissue>.csv (written by
    save_quality_metrics() into cfg["output_dir"] during that tissue's run_analysis(),
    then moved into cfg["output_dir"]/supplementary/ by run_analysis()'s closing
    organize_case_outputs() call) into one combined quality_metrics_all_tissues.csv
    under `output_dir`
    (paths.base_output_dir from the YAML config) -- the same "loop over
    tissue_configs, write to base_output_dir" pattern rdpfa.plots.analyze_exchange_flux_changes
    uses, called from analysis.py's __main__ after the per-tissue loop rather than
    threaded through run_analysis()'s return value.

    Tissues whose file is missing (run_analysis failed before reaching that step, or
    was never run) are skipped with a warning rather than raising. Returns an empty
    DataFrame (with a warning, no file written) if nothing was found.
    """
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for cfg in tissue_configs:
        tissue = cfg.get("tissue", "unknown")
        tissue_output_dir = cfg.get("output_dir")
        if not tissue_output_dir:
            logging.warning(f"[{tissue}] No output_dir in tissue config -- skipping in combined quality report")
            continue

        path = os.path.join(tissue_output_dir, "supplementary", f"quality_metrics_{tissue}.csv")
        if not os.path.exists(path):
            logging.warning(f"[{tissue}] {path} not found -- skipping in combined quality report")
            continue

        rows.append(pd.read_csv(path))

    if not rows:
        logging.warning("No per-tissue quality_metrics_<tissue>.csv found to aggregate.")
        return pd.DataFrame()

    combined = pd.concat(rows, ignore_index=True)
    out_path = os.path.join(output_dir, "quality_metrics_all_tissues.csv")
    combined.to_csv(out_path, index=False)
    logging.info(f"Combined quality metrics for {len(combined)} tissue(s) saved: {out_path}")
    return combined


def rank_pathways_unique_only(
    df: pd.DataFrame,
    kegg_pathway_counts: Dict[str, int],
    candidate_pathways: List[str],
) -> pd.DataFrame:
    """
    Step 1: rank^unique(P) -- the same lexicographic ranking as
    rdpfa.plots.rank_pathways_lexicographic (f_P descending, |Delta_P| tie-break
    descending), recomputed over U(P) = {r in R(P): n_r == 1} only -- active reactions
    (df is merged_df/drf_df, same input rank_pathways_lexicographic takes) annotated to
    exactly one non-overview KEGG pathway per load_kegg_pathway_counts(). Reactions with
    n_r == 0 (no KEGG match at all) and n_r > 1 (shared across pathways) are both
    excluded from U(P) -- only genuinely unique-annotated reactions count, so a pathway
    made up entirely of KEGG-unmapped reactions gets n_unique=0, not "fully unique".

    candidate_pathways fixes the pathway universe so rank^all and rank^unique stay
    directly comparable by compare_pathway_rankings() below -- always call this with
    candidate_pathways=ranking_all["Pathways"].tolist(), where ranking_all is
    rank_pathways_lexicographic()'s output for the same df.

    Mirrors T_P/Delta_P/f_P, but:
      - T_unique^(g) = sum_{r in U(P)} |v_r^(g)|, summed directly off flux_control/
        flux_experimental -- no near-zero clamp (unlike
        analyze_pathway_flux_difference's path_sums), since U(P) is a small subset and
        clamping would require re-deriving path_sums per subset.
      - f_P,unique = |{r in U(P): D_r=1}| / |U(P)|. The denominator is |U(P)| itself,
        NOT the full pathway_db-annotated reaction count rank_pathways_lexicographic's
        f_P divides by -- U(P) only exists as a subset of *active* reactions in the
        first place, so there's no analogous "full annotation" count to normalize
        against here.
      - log2fc_flux_diff_unique = |log2(T_experimental_unique / T_control_unique)|
        (0.0 if T_control_unique < 1e-6, i.e. undefined -- same convention as
        rank_pathways_lexicographic's log2fc_flux_diff, which this tie-break mirrors
        in place of the old raw abs_flux_diff_unique).

    Pathways with |U(P)| == 0 (every active reaction annotated to that pathway is
    either shared or KEGG-unmapped) get f_P_unique=0.0/log2fc_flux_diff_unique=0.0
    and sort to the bottom among ties -- that means "no unique-only evidence", not
    "no DRF signal". Read their d_P in compare_pathway_rankings()'s per_pathway table
    together with n_unique before calling a big rank shift an overlap-driven false
    positive.

    Returns columns [Pathways, n_unique, n_drf_unique, f_P_unique,
    log2fc_flux_diff_unique, abs_flux_diff_unique], one row per candidate_pathways
    entry, sorted most-reorganised first with a stable (mergesort) tie-break so
    repeated runs on the same input always agree, which matters more here than in
    rank_pathways_lexicographic since many pathways can tie at f_P_unique=0.0 when
    U(P) is small.
    """
    columns = [
        "Pathways", "n_unique", "n_drf_unique", "f_P_unique",
        "log2fc_flux_diff_unique", "abs_flux_diff_unique",
    ]
    if "Pathways" not in df.columns or "DRF_category" not in df.columns:
        return pd.DataFrame(columns=columns)
    if not candidate_pathways:
        return pd.DataFrame(columns=columns)

    exploded = _explode_pathways(df)
    if "reaction_id" in exploded.columns:
        n_r = exploded["reaction_id"].map(kegg_pathway_counts).fillna(0).astype(int)
    else:
        n_r = pd.Series(0, index=exploded.index)
    unique_only = exploded[n_r == 1]
    has_flux = {"flux_control", "flux_experimental"}.issubset(unique_only.columns)

    rows = []
    for pathway in candidate_pathways:
        pw_df = unique_only[unique_only["Pathways"] == pathway]
        n_unique = len(pw_df)
        n_drf_unique = int(pw_df["DRF_category"].isin(DRF_SIGNIFICANT_CATEGORIES).sum())
        f_p_unique = (n_drf_unique / n_unique) if n_unique else 0.0

        abs_flux_diff_unique = 0.0
        log2fc_flux_diff_unique = 0.0
        if has_flux and n_unique:
            t_control = float(pw_df["flux_control"].abs().sum())
            t_experimental = float(pw_df["flux_experimental"].abs().sum())
            abs_flux_diff_unique = abs(t_experimental - t_control)
            if t_control >= 1e-6:
                log2fc_flux_diff_unique = abs(float(np.log2(max(t_experimental, 1e-6) / t_control)))

        rows.append({
            "Pathways": pathway,
            "n_unique": n_unique,
            "n_drf_unique": n_drf_unique,
            "f_P_unique": f_p_unique,
            "log2fc_flux_diff_unique": log2fc_flux_diff_unique,
            "abs_flux_diff_unique": abs_flux_diff_unique,
        })

    ranking = pd.DataFrame(rows, columns=columns)
    if ranking.empty:
        return ranking

    return ranking.sort_values(
        by=["f_P_unique", "log2fc_flux_diff_unique"], ascending=[False, False], kind="mergesort"
    ).reset_index(drop=True)


def compare_pathway_rankings(
    ranking_all: pd.DataFrame,
    ranking_unique: pd.DataFrame,
    top_k: int = 10,
) -> Dict:
    """
    Step 2: compare rank^all(P) (rdpfa.plots.rank_pathways_lexicographic's output)
    against rank^unique(P) (rank_pathways_unique_only() above) for one tissue
    comparison. Row order in both inputs IS the ranking (position 0 = rank 1), so this
    never re-sorts either input -- it only reads positions off them.

    Normal usage passes rank_pathways_unique_only(..., candidate_pathways=
    ranking_all["Pathways"].tolist()), so both inputs cover the identical pathway set.
    If they don't (e.g. ranking_all was filtered after the fact), the comparison is
    restricted to the intersection and a warning is logged -- rho_spearman/J_k/d_P are
    only meaningful over a shared universe.

    Returns a dict:
      rho_spearman -- Spearman rank correlation of rank^all(P) vs rank^unique(P) over
                      every shared pathway. NaN (not 0.0) when fewer than 2 pathways
                      are shared, since correlation is undefined there, not "no
                      correlation" -- callers should report it as n/a.
      top_k        -- the k actually used for J_k, i.e. min(top_k, n_shared) -- clamped
                      so J_k stays well-defined (1.0 for "the whole shared universe is
                      the top-k") on small runs instead of raising or coming back NaN.
      J_k          -- Jaccard index of {top-k pathways by rank^all} vs {top-k by
                      rank^unique} within the shared universe.
      per_pathway  -- DataFrame [Pathways, rank_all, rank_unique, d_P, n_unique], one
                      row per shared pathway, sorted by d_P descending -- large-d_P
                      pathways (high in rank^all, low in rank^unique or vice versa) are
                      the overlap-driven false-positive candidates and sort to the top.
                      n_unique (from ranking_unique) rides along so a big d_P next to a
                      tiny n_unique reads as "rank^unique had almost no evidence here",
                      not "removing shared reactions genuinely demoted this pathway".
    """
    all_pathways = list(ranking_all["Pathways"]) if not ranking_all.empty else []
    unique_pathways = list(ranking_unique["Pathways"]) if not ranking_unique.empty else []
    shared = set(all_pathways) & set(unique_pathways)

    if set(all_pathways) != set(unique_pathways):
        only_all = set(all_pathways) - set(unique_pathways)
        only_unique = set(unique_pathways) - set(all_pathways)
        logging.warning(
            "rank^all and rank^unique pathway universes differ -- "
            f"{len(only_all)} only in rank^all, {len(only_unique)} only in rank^unique; "
            f"comparison restricted to the {len(shared)} shared pathways. Pass "
            "rank_pathways_unique_only(candidate_pathways=ranking_all['Pathways'].tolist()) "
            "to keep the two universes identical."
        )

    rank_all_pos = {p: i + 1 for i, p in enumerate(all_pathways)}
    rank_unique_pos = {p: i + 1 for i, p in enumerate(unique_pathways)}
    n_unique_map = (
        dict(zip(ranking_unique["Pathways"], ranking_unique["n_unique"]))
        if "n_unique" in ranking_unique.columns else {}
    )

    per_pathway = pd.DataFrame(
        [
            {
                "Pathways": p,
                "rank_all": rank_all_pos[p],
                "rank_unique": rank_unique_pos[p],
                "d_P": abs(rank_all_pos[p] - rank_unique_pos[p]),
                "n_unique": n_unique_map.get(p, 0),
            }
            for p in shared
        ],
        columns=["Pathways", "rank_all", "rank_unique", "d_P", "n_unique"],
    )
    if not per_pathway.empty:
        per_pathway = per_pathway.sort_values(
            by="d_P", ascending=False, kind="mergesort"
        ).reset_index(drop=True)

    n_shared = len(shared)
    if n_shared >= 2:
        # rank_all/rank_unique are already rank values (1..n_shared, no ties by
        # construction), so Pearson correlation of the two columns IS Spearman's rho --
        # computed directly rather than via .corr(method="spearman"), which pulls in
        # scipy under the hood and isn't a declared project dependency.
        rho_spearman = float(per_pathway["rank_all"].corr(per_pathway["rank_unique"]))
    else:
        rho_spearman = float("nan")

    k = min(top_k, n_shared)
    if k > 0:
        top_all = {p for p in shared if rank_all_pos[p] <= k}
        top_unique = {p for p in shared if rank_unique_pos[p] <= k}
        union = top_all | top_unique
        j_k = (len(top_all & top_unique) / len(union)) if union else 1.0
    else:
        j_k = float("nan")

    return {
        "rho_spearman": rho_spearman,
        "top_k": k,
        "J_k": j_k,
        "per_pathway": per_pathway,
    }


def save_ranking_comparison(comparison: Dict, output_dir: str, tissue: str) -> pd.DataFrame:
    """
    Write compare_pathway_rankings()'s per-pathway output for one tissue:
    ranking_comparison_<tissue>.csv = comparison["per_pathway"] -- the d_P table, worst
    (most rank-shifted) pathway first. Open this to find overlap-driven false-positive
    candidates.

    Summary-level stats (rho_spearman/J_k) are written separately by
    save_ranking_quality() below.

    Returns comparison["per_pathway"] itself.
    """
    os.makedirs(output_dir, exist_ok=True)

    per_pathway = comparison.get("per_pathway", pd.DataFrame())
    per_pathway_path = os.path.join(output_dir, f"ranking_comparison_{tissue}.csv")
    per_pathway.to_csv(per_pathway_path, index=False)

    logging.info(f"[{tissue}] Ranking comparison (rank^all vs rank^unique) -> {per_pathway_path}")
    return per_pathway


def save_ranking_quality(
    comparison: Dict,
    output_dir: str,
    tissue: str,
) -> pd.DataFrame:
    """
    Write one tissue's overall rank^all-vs-rank^unique summary as
    ranking_quality_<tissue>.csv -- single row:
    {tissue, rho_spearman, top_k, J_k, n_pathways}.

    Returns the summary row as a one-row DataFrame.
    """
    os.makedirs(output_dir, exist_ok=True)

    per_pathway = comparison.get("per_pathway", pd.DataFrame())

    summary_row = {
        "tissue": tissue,
        "rho_spearman": comparison.get("rho_spearman", float("nan")),
        "top_k": comparison.get("top_k", 0),
        "J_k": comparison.get("J_k", float("nan")),
        "n_pathways": len(per_pathway),
    }
    summary_df = pd.DataFrame([summary_row])
    summary_path = os.path.join(output_dir, f"ranking_quality_{tissue}.csv")
    summary_df.to_csv(summary_path, index=False)

    logging.info(
        f"[{tissue}] Ranking quality: rho_spearman={summary_row['rho_spearman']:.3f}, "
        f"J_{summary_row['top_k']}={summary_row['J_k']:.3f} -> {summary_path}"
    )
    return summary_df


def aggregate_ranking_quality(tissue_configs: List[dict], output_dir: str) -> pd.DataFrame:
    """
    Collect every tissue's ranking_quality_<tissue>.csv (written by
    save_ranking_quality() into cfg["output_dir"], then moved into
    cfg["output_dir"]/supplementary/ by run_analysis()'s closing
    organize_case_outputs() call) into one combined
    ranking_quality_all_tissues.csv under `output_dir` -- same "loop over
    tissue_configs, write to base_output_dir" pattern as aggregate_quality_metrics()
    above. Tissues whose file is missing are skipped with a warning rather than
    raising. Returns an empty DataFrame (with a warning, no file written) if nothing
    was found.
    """
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for cfg in tissue_configs:
        tissue = cfg.get("tissue", "unknown")
        tissue_output_dir = cfg.get("output_dir")
        if not tissue_output_dir:
            logging.warning(f"[{tissue}] No output_dir in tissue config -- skipping in combined ranking quality report")
            continue

        path = os.path.join(tissue_output_dir, "supplementary", f"ranking_quality_{tissue}.csv")
        if not os.path.exists(path):
            logging.warning(f"[{tissue}] {path} not found -- skipping in combined ranking quality report")
            continue

        rows.append(pd.read_csv(path))

    if not rows:
        logging.warning("No per-tissue ranking_quality_<tissue>.csv found to aggregate.")
        return pd.DataFrame()

    combined = pd.concat(rows, ignore_index=True)
    out_path = os.path.join(output_dir, "ranking_quality_all_tissues.csv")
    combined.to_csv(out_path, index=False)
    logging.info(f"Combined ranking quality for {len(combined)} tissue(s) saved: {out_path}")
    return combined
