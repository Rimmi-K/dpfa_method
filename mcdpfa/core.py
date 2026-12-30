"""Select Candidate metabolites by turnover and Linking metabolites by distinct reaction support."""

import os
import re
import logging
import json
import pandas as pd
from collections import defaultdict
from typing import Dict, Iterable, Optional, Tuple, List

try:
    from cobra import Model
except Exception:
    Model = object

try:
    from ..utils.pathway_database import PathwayDatabase
except Exception:
    PathwayDatabase = object

from ..working_values import TAU_F
from ..utils.turnover import (
    DEFAULT_MIN_FLUX,
    DEFAULT_SCC_EFFECT,
    compute_metabolite_turnover_by_subsystem,
    continuous_turnover,
    log2fc_from_turnover,
    metabolite_turnover_switches,
    scc_adj_from_turnover,
)
from .specificity import (
    apply_metabolite_weights,
    compute_pair_drf_fractions,
    get_metabolite_weights,
    informative_reaction_ids,
)

SCORES = ("scc_adj", "log2fc")
# f_glob >= 1/13: the pre-set operating point "most currency pairs removed while >= 90 % of the
# non-currency pairs are kept" on Gerosa + Ishii (removes 74 % / 9 %); wscc_rules5/task2_operating_points.csv.
DEFAULT_F_GLOB_MIN = TAU_F
DEFAULT_EXTEND_SCC_THRESHOLD = 0.3
SELECTION_VERSION = "mcdpfa_linking_v3"
MIN_LINKING_PATHWAYS = 2
METABOLITE_PATHWAY_KEYS = ["metabolite_id", "Pathway Group"]


def build_structural_membership(
    model_control,
    model_experimental,
    reaction_to_pathways,
    pathways_filter=None,
    excluded_pathways=None,
    pathway_merging=None,
):
    """Full selected-pathway membership, independent of flux or turnover availability.

    Accept COBRA models or their JSON dictionaries. Retain compartment-specific IDs,
    and union nonzero stoichiometric participation across both context models.
    ``reaction_to_pathways`` is the production PathwayDatabase lookup. Pathway merging,
    when explicitly configured, applies the same labels as the quantitative table.
    """
    selected = None if pathways_filter is None else set(pathways_filter)
    excluded = set(excluded_pathways or ())
    groups = {old: new for new, old_names in (pathway_merging or {}).items() for old in old_names}
    members, metadata = {}, {}
    for model in (model_control, model_experimental):
        if model is None:
            continue
        is_json = isinstance(model, dict)
        for met in model["metabolites"] if is_json else model.metabolites:
            mid = met["id"] if is_json else met.id
            name = met.get("name", mid) if is_json else getattr(met, "name", mid)
            comp = met.get("compartment") if is_json else getattr(met, "compartment", None)
            comp = comp or (mid.rsplit("_", 1)[1] if "_" in mid else "?")
            if mid in metadata and metadata[mid][1] != comp:
                raise ValueError(f"Conflicting compartments for metabolite {mid}")
            metadata[mid] = (name, comp)
        for rxn in model["reactions"] if is_json else model.reactions:
            rid = rxn["id"] if is_json else rxn.id
            stoich = rxn["metabolites"] if is_json else rxn.metabolites
            for pathway in reaction_to_pathways(rid) or ():
                group = groups.get(pathway, pathway)
                if pathway in excluded or (selected is not None and group not in selected):
                    continue
                for met, coefficient in stoich.items():
                    if coefficient != 0:
                        mid = met if is_json else met.id
                        members.setdefault((mid, pathway, group), set()).add(rid)
    return pd.DataFrame(
        [
            dict(
                metabolite_id=mid,
                Metabolite_name=metadata[mid][0],
                Compartment=metadata[mid][1],
                **{"Metabolic Pathways": pathway, "Pathway Group": group},
                Reactions=";".join(sorted(rxns)),
            )
            for (mid, pathway, group), rxns in sorted(members.items())
        ],
        columns=[
            "metabolite_id",
            "Metabolite_name",
            "Compartment",
            "Metabolic Pathways",
            "Pathway Group",
            "Reactions",
        ],
    )


def candidate_metabolite_ids(df: pd.DataFrame, pathways_filter=None):
    """Candidates from unchanged production pair gates; never inferred from linkage."""
    if df.empty:
        return set()
    selected = df if pathways_filter is None else df[df["Pathway Group"].isin(pathways_filter)]
    return set(selected.loc[selected["passes"] & selected["pair_class"].eq("graded"), "metabolite_id"])


def pathway_reaction_sets(membership: pd.DataFrame, informative_reactions=None) -> pd.Series:
    """Structural reaction sets per metabolite and displayed pathway group."""
    sets = membership.groupby(METABOLITE_PATHWAY_KEYS)["Reactions"].agg(
        lambda rows: frozenset(rid for row in rows.dropna() for rid in row.split(";") if rid)
    )
    if informative_reactions is not None:
        sets = sets.map(lambda reactions: reactions & informative_reactions)
    return sets.loc[sets.map(bool).astype(bool)]


def classify_metabolite_nodes(
    df: pd.DataFrame,
    pathways_filter=None,
    min_linking_pathways: int = 2,
    *,
    structural_membership: pd.DataFrame,
    informative_reactions=None,
):
    """Count distinct nonempty reaction sets only for passing metabolite–pathway pairs."""
    if min_linking_pathways < 2:
        raise ValueError("min_linking_pathways must be at least 2")
    membership = structural_membership
    if pathways_filter is not None:
        membership = membership[membership["Pathway Group"].isin(pathways_filter)]
    counts = membership.groupby("metabolite_id")["Pathway Group"].nunique().to_frame("n_selected_pathways")
    candidates = candidate_metabolite_ids(df, pathways_filter)
    if not candidates <= set(counts.index):
        raise ValueError("Candidate outside the selected pathways")
    selected = df if pathways_filter is None or df.empty else df[df["Pathway Group"].isin(pathways_filter)]
    passing = (
        selected.loc[selected["passes"] & selected["pair_class"].eq("graded")].groupby("metabolite_id").size()
        if not selected.empty
        else pd.Series(dtype=int)
    )
    counts["n_passing_pairs"] = passing.reindex(counts.index, fill_value=0).astype(int)
    counts["candidate"] = counts.index.isin(candidates)
    support = pathway_reaction_sets(membership, informative_reactions)
    passing_pairs = selected.loc[selected["passes"] & selected["pair_class"].eq("graded")]
    keys = pd.MultiIndex.from_frame(passing_pairs[METABOLITE_PATHWAY_KEYS].drop_duplicates())
    reaction_counts = support.reindex(keys).groupby(level="metabolite_id").nunique()
    counts["n_distinct_reaction_sets"] = reaction_counts.reindex(counts.index, fill_value=0).astype(int)
    counts["linking"] = counts["n_distinct_reaction_sets"] >= min_linking_pathways
    counts["selection_version"] = SELECTION_VERSION
    return counts.reset_index()


def annotate_metabolite_selection(
    df, structural_membership, pathways_filter=None, min_linking_pathways=2, *, informative_reactions=None
):
    """Attach ID-based node flags without changing any quantitative pair value."""
    classes = classify_metabolite_nodes(
        df,
        pathways_filter,
        min_linking_pathways,
        structural_membership=structural_membership,
        informative_reactions=informative_reactions,
    )
    result = df.copy()
    flags = classes.set_index("metabolite_id")
    for flag in ("candidate", "linking"):
        result[flag + "_metabolite"] = result["metabolite_id"].map(flags[flag]).eq(True)
    for column in ("n_selected_pathways", "n_distinct_reaction_sets"):
        result[column] = result["metabolite_id"].map(flags[column]).fillna(0).astype(int)
    result["selected_metabolite"] = result["linking_metabolite"]
    result["selection_version"] = SELECTION_VERSION
    return result, classes


def export_selection_tables(df, classes, membership, output_dir, tissue, criteria=None):
    """Write explicitly versioned mc-DPFA exports; never overwrite legacy root files."""
    target = os.path.join(output_dir, SELECTION_VERSION)
    os.makedirs(target, exist_ok=True)
    for table, stem in [
        (df, "mcdpfa_full"),
        (classes, "mcdpfa_metabolite_classes"),
        (membership.assign(selection_version=SELECTION_VERSION), "mcdpfa_structural_membership"),
    ]:
        table.to_csv(os.path.join(target, f"{stem}_{tissue}.csv"), index=False, float_format="%.17g")
    with open(os.path.join(target, f"mcdpfa_selection_metadata_{tissue}.json"), "w") as handle:
        json.dump(
            dict(
                selection_version=SELECTION_VERSION,
                selected_metabolite_means="Linking without switches",
                structural_scope="union of context models; nonzero stoichiometry; compartment-specific IDs",
                linking_reaction_set_rule="distinct nonempty informative DRF sets among passing pathway groups",
                criteria=criteria or {},
                quantitative_values_recomputed=not bool((criteria or {}).get("quantitative_source")),
            ),
            handle,
            indent=2,
        )
        handle.write("\n")
    return target


def turnover_map_pages(
    df,
    pathways_filter=None,
    pathway_pages=None,
    *,
    structural_membership,
    score="scc_adj",
    log2fc_threshold=0.5,
    extend_pathways=False,
    extend_scc_threshold=DEFAULT_EXTEND_SCC_THRESHOLD,
    min_pathway_coverage=MIN_LINKING_PATHWAYS,
    informative_reactions=None,
    excluded_display_pathways=(),
):
    """Count distinct nonempty DRF support sets, using structural sets if DRF is unavailable."""
    reaction_sets = pathway_reaction_sets(structural_membership, informative_reactions)
    df = df.loc[~df["Pathway Group"].isin(excluded_display_pathways)]
    if pathways_filter is not None:
        pathways_filter = [pathway for pathway in pathways_filter if pathway not in excluded_display_pathways]
    if score == "scc_adj":
        value_column = "SCC_adj"
        passing = df["passes"] & df["pair_class"].eq("graded")
    else:
        value_column = "log2FC_fluxsum"
        passing = df[value_column].abs() > log2fc_threshold
    passing = df[passing & ~df["metabolite_switch"]]
    pages = (pathway_pages or [pathways_filter]) if score == "scc_adj" else [pathways_filter]
    for page in pages:
        if page is not None:
            page = [pathway for pathway in page if pathway not in excluded_display_pathways]
        main = passing if page is None else passing[passing["Pathway Group"].isin(page)]
        pairs = main.assign(map_role="main")
        if score == "scc_adj" and extend_pathways and pathways_filter:
            extra = passing[
                ~passing["Pathway Group"].isin(pathways_filter)
                & passing["metabolite_id"].isin(main["metabolite_id"])
                & (passing[value_column].abs() >= extend_scc_threshold)
            ]
            pairs = pd.concat([pairs, extra.assign(map_role="extra")])
        keys = pd.MultiIndex.from_frame(pairs[METABOLITE_PATHWAY_KEYS])
        sets = reaction_sets.reindex(keys).to_numpy()
        pairs = pairs.assign(_reaction_set=sets).dropna(subset="_reaction_set")
        counts = pairs.groupby("metabolite_id")["_reaction_set"].transform("nunique")
        pairs = pairs.loc[counts >= max(MIN_LINKING_PATHWAYS, min_pathway_coverage)].drop(
            columns="_reaction_set"
        )
        if score == "scc_adj":
            context = df[
                df["metabolite_id"].isin(pairs["metabolite_id"])
                & df["pair_class"].eq("graded")
                & ~df["passes"]
            ]
            if page is not None:
                context = context[context["Pathway Group"].isin(page)]
            pairs = pd.concat(
                [
                    pairs.assign(map_linking_evidence=True),
                    context.assign(map_role="main", map_linking_evidence=False),
                ]
            )
        else:
            pairs = pairs.assign(map_linking_evidence=True)
        # Within a merged group prefer a qualifying effect, then the largest magnitude.
        pairs = (
            pairs.assign(_magnitude=pairs[value_column].abs())
            .sort_values(["map_linking_evidence", "_magnitude"], ascending=False)
            .drop(columns="_magnitude")
            .drop_duplicates(METABOLITE_PATHWAY_KEYS)
        )
        extra_rows = pairs.loc[pairs["map_role"].eq("extra"), "Pathway Group"].drop_duplicates().tolist()
        order = None if page is None else list(page) + extra_rows
        yield pairs, order, list(page) if extra_rows and page is not None else None


def plot_turnover_maps(maps, tissue, output_dir, score="scc_adj", heatmap_paths=None, heatmap_tables=None):
    """Render the same matrices for standalone and combined figures."""
    from .plots import SCC_LABEL, plot_fluxsum_log2fc_heatmap

    plot_kwargs = (
        dict(
            value_column="SCC_adj",
            value_label=SCC_LABEL,
            annot_fmt=".2f",
            value_limits=(-1, 1),
            merge_decimals=2,
        )
        if score == "scc_adj"
        else {}
    )
    for page_number, (pairs, order, bold_pathways) in enumerate(maps, start=1):
        display = pairs.copy()
        # Keep distinct IDs separate even when model names or configured aliases coincide.
        shared_name = display.groupby("Metabolites")["metabolite_id"].transform("nunique").gt(1)
        display.loc[shared_name, "Metabolites"] += " [" + display.loc[shared_name, "metabolite_id"] + "]"
        path = plot_fluxsum_log2fc_heatmap(
            display,
            tissue=tissue,
            output_dir=output_dir,
            pathways_filter=order,
            bold_pathways=bold_pathways,
            file_suffix="" if page_number == 1 else f"_page{page_number}",
            heatmap_tables=heatmap_tables,
            show_empty=True,
            **plot_kwargs,
        )
        if heatmap_paths is not None and path is not None:
            heatmap_paths.append(path)


def annotate_turnover_map_roles(df, classes, maps):
    """Record the drawn pairs and the subset that justified linkage."""
    df["map_role"] = ""
    df["map_linking_evidence"] = False
    for pairs, _, _ in maps:
        df.loc[pairs.index, "map_role"] = pairs["map_role"]
        df.loc[pairs.index[pairs["map_linking_evidence"]], "map_linking_evidence"] = True
    displayed_ids = df.loc[df["map_role"].ne(""), "metabolite_id"]
    df["displayed_linking_metabolite"] = df["metabolite_id"].isin(displayed_ids)
    classes["displayed_linking_metabolite"] = classes["metabolite_id"].isin(displayed_ids)


def shorten_names(name: str, shortcuts: Optional[Dict[str, str]] = None) -> str:
    """Apply optional name shortcuts, then trim long IUPAC-style metabolite names."""
    if shortcuts and name in shortcuts:
        return shortcuts[name]
    name = re.sub(r"\(.*?\)", "", name).strip()
    if len(name) > 40:
        name = name[:37] + "..."
    return name


def analyze_mets_turnover(
    model: "Model",
    model_experimental: "Model",
    model_control: "Model",
    pathway_db: "PathwayDatabase",
    output_dir: str,
    tissue: str = "unknown",
    exclude_subsystems: Optional[Iterable[str]] = ("Unknown",),
    log2fc_threshold: float = 0.5,
    min_flux: float = DEFAULT_MIN_FLUX,
    pathways_filter: Optional[list] = None,
    min_pathway_coverage: int = 2,
    merge_compartments: bool = True,
    metabolite_shortcuts: Optional[Dict[str, str]] = None,
    pathway_merging: Optional[Dict[str, List[str]]] = None,
    metabolite_weighting: str = "specificity",
    drf_df: Optional[pd.DataFrame] = None,
    specificity_a: float = 1.0,
    specificity_b: float = -1.0,
    score: str = "scc_adj",
    scc_threshold: float = DEFAULT_SCC_EFFECT,
    f_glob_min: Optional[float] = DEFAULT_F_GLOB_MIN,
    extend_pathways: bool = False,
    extend_scc_threshold: float = DEFAULT_EXTEND_SCC_THRESHOLD,
    pathway_pages: Optional[List[List[str]]] = None,
    heatmap_paths: Optional[List[str]] = None,
    heatmap_tables: Optional[List[pd.DataFrame]] = None,
    excluded_display_pathways: Iterable[str] = (),
    compact_output: bool = False,
) -> Tuple[
    pd.DataFrame,
    Dict[Tuple[str, str], List[Tuple[str, float]]],
    Dict[Tuple[str, str], List[Tuple[str, float]]],
]:
    """Compute turnover, classify metabolite–pathway pairs and export tables and heatmaps."""
    if score not in SCORES:
        raise ValueError(f"unknown mc-DPFA score: {score!r} (expected one of {SCORES})")

    if tissue == "liver":
        log2fc_threshold = 1.5

    os.makedirs(output_dir, exist_ok=True)

    # Keep every annotated pathway for the global metabolite-switch check. The
    # score/normalization and exports retain their configured pathway exclusions.
    flux_experimental, all_rxns_experimental = compute_metabolite_turnover_by_subsystem(
        model_experimental,
        pathway_db,
        return_rxns=True,
        store_contribs=True,
    )
    flux_control, all_rxns_control = compute_metabolite_turnover_by_subsystem(
        model_control,
        pathway_db,
        return_rxns=True,
        store_contribs=True,
    )
    all_turnover_e = continuous_turnover(all_rxns_experimental, model_experimental)
    all_turnover_c = continuous_turnover(all_rxns_control, model_control)
    switch_ids = metabolite_turnover_switches(all_turnover_e, all_turnover_c)
    excluded = set(exclude_subsystems or ())

    def included(table):
        return {key: value for key, value in table.items() if key[1] not in excluded}

    flux_experimental, flux_control = included(flux_experimental), included(flux_control)
    rxns_experimental, rxns_control = included(all_rxns_experimental), included(all_rxns_control)

    logging.info(
        f"[{tissue}] mcPFA raw entries: experimental={len(flux_experimental)}, control={len(flux_control)}"
    )

    all_keys = set(flux_experimental.keys()) | set(flux_control.keys())
    logging.info(f"[{tissue}] mcPFA shared entries: {len(all_keys)}")

    log2fc_map = log2fc_from_turnover(flux_experimental, flux_control, min_flux=min_flux)

    weights = get_metabolite_weights(
        metabolite_weighting,
        model_control,
        model_experimental,
        drf_df,
        a=specificity_a,
        b=specificity_b,
    )
    if weights is not None:
        log2fc_map = apply_metabolite_weights(log2fc_map, weights)

    # Scheme C: full turnover, then a global metabolite-switch display filter.
    turnover_e, turnover_c = included(all_turnover_e), included(all_turnover_c)
    scc_table, r_tilde = scc_adj_from_turnover(
        turnover_e, turnover_c, min_flux=min_flux, effect=scc_threshold
    )
    fractions = {}
    if drf_df is not None:
        fractions = compute_pair_drf_fractions(
            model_control,
            model_experimental,
            drf_df,
            pathway_db.get_pathways_for_reaction,
            exclude_subsystems,
        )
    elif score == "scc_adj" and f_glob_min is not None:
        logging.warning(f"[{tissue}] mcPFA: no drf_df, the f_glob filter is not applied")
    logging.info(
        f"[{tissue}] mcPFA SCC_adj: r_tilde={r_tilde:.4g}, full turnover including On/Off; "
        f"{len(switch_ids)} metabolites switch across all annotated pathways, "
        f"{sum(v['pair_class'] == 'graded' for v in scc_table.values())} graded pairs"
    )

    rows = []

    def _extract_compartment(met_obj, met_id_str: str) -> str:
        comp = getattr(met_obj, "compartment", None) if met_obj is not None else None
        if comp:
            return str(comp)
        parts = met_id_str.rsplit("_", 1)
        if len(parts) == 2 and parts[1]:
            return parts[1]
        return "?"

    def _format_reactions_for_key(key: Tuple[str, str], top_n: Optional[int] = None) -> str:
        lst_e = rxns_experimental.get(key, [])
        lst_c = rxns_control.get(key, [])
        score = defaultdict(float)
        for rid, c in lst_e:
            if c > score[rid]:
                score[rid] = c
        for rid, c in lst_c:
            if c > score[rid]:
                score[rid] = c
        # largest contribution first; equal contributions by id, so the column is the same in every run
        ordered = sorted(score.items(), key=lambda x: (-x[1], x[0]))
        if top_n is not None:
            ordered = ordered[:top_n]
        return ";".join([rid for rid, _ in ordered])

    for met_id, subsystem in sorted(set(log2fc_map) | set(scc_table)):
        log2fc = log2fc_map.get((met_id, subsystem), float("nan"))
        met = None
        try:
            met = model.metabolites.get_by_id(met_id)
            base_name = shorten_names(met.name, metabolite_shortcuts)
        except Exception:
            base_name = met_id

        if merge_compartments:
            mlabel = base_name
        else:
            comp = _extract_compartment(met, met_id)
            mlabel = f"{base_name} ({comp})"

        key = (met_id, subsystem)
        rxn_str = _format_reactions_for_key(key, top_n=None)
        scc = scc_table.get(key, {})
        frac = fractions.get(key, {})
        scc_adj = scc.get("scc_adj", float("nan"))
        f_glob = frac.get("f_glob", float("nan"))
        passes = (
            scc.get("pair_class") == "graded"  # never one-sided or sub-floor pairs
            and abs(scc_adj) >= scc_threshold
            and (not fractions or f_glob_min is None or f_glob >= f_glob_min)
        )

        rows.append(
            {
                "metabolite_id": met_id,
                "Metabolites": mlabel,
                "Metabolic Pathways": subsystem,
                "log2FC_fluxsum": log2fc,
                "T_experimental": scc.get("T_exp", float("nan")),
                "T_control": scc.get("T_ctrl", float("nan")),
                "r_tilde": r_tilde,
                "SCC_adj": scc_adj,
                # pairs made only of On/Off reactions have no turnover left and no SCC_adj
                "pair_class": scc.get("pair_class", "on_off_only"),
                "a_mP": frac.get("a_mP", float("nan")),
                "A_m": frac.get("A_m", float("nan")),
                "f_glob": f_glob,
                "passes": bool(passes),
                "Reactions": rxn_str,
            }
        )

    if not log2fc_map:
        logging.warning(f"[{tissue}] mcPFA no entries passed min_flux={min_flux}")
    else:
        vals = list(log2fc_map.values())
        logging.info(
            f"[{tissue}] mcPFA log2fc stats: min={min(vals):.3f}, "
            f"max={max(vals):.3f}, mean={sum(vals) / len(vals):.3f}"
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "metabolite_id",
            "Metabolites",
            "Metabolic Pathways",
            "log2FC_fluxsum",
            "T_experimental",
            "T_control",
            "r_tilde",
            "SCC_adj",
            "pair_class",
            "a_mP",
            "A_m",
            "f_glob",
            "passes",
            "Reactions",
        ],
    )
    if pathway_merging and "Metabolic Pathways" in df.columns:
        reverse_mapping = {}
        for new_name, old_names in pathway_merging.items():
            for old_name in old_names:
                reverse_mapping[old_name] = new_name

        original_pathways = df["Metabolic Pathways"].nunique()
        df["Pathway Group"] = df["Metabolic Pathways"].map(
            lambda x: reverse_mapping.get(x, x) if pd.notna(x) else x
        )
        merged_pathways = df["Pathway Group"].nunique()

        lead = ["metabolite_id", "Metabolites", "Metabolic Pathways", "Pathway Group"]
        df = df[lead + [c for c in df.columns if c not in lead]]

        logging.info(
            f"[{tissue}] Applied pathway merging to mcPFA: "
            f"{original_pathways} original pathways → {merged_pathways} pathway groups"
        )
    else:
        df["Pathway Group"] = df["Metabolic Pathways"]

    map_membership = build_structural_membership(
        model_control,
        model_experimental,
        pathway_db.get_pathways_for_reaction,
        None if extend_pathways else pathways_filter,
        exclude_subsystems,
        pathway_merging,
    )
    membership = (
        map_membership[map_membership["Pathway Group"].isin(pathways_filter)]
        if extend_pathways and pathways_filter is not None
        else map_membership
    )
    informative = informative_reaction_ids(drf_df) if drf_df is not None else None
    df, classes = annotate_metabolite_selection(
        df,
        membership,
        pathways_filter,
        max(MIN_LINKING_PATHWAYS, min_pathway_coverage),
        informative_reactions=informative,
    )
    df["metabolite_switch"] = df.metabolite_id.isin(switch_ids)
    classes["metabolite_switch"] = classes.metabolite_id.isin(switch_ids)
    df["selected_metabolite"] = df["linking_metabolite"] & ~df["metabolite_switch"]
    excluded_display_pathways = tuple(excluded_display_pathways)
    maps = list(
        turnover_map_pages(
            df,
            pathways_filter,
            pathway_pages,
            structural_membership=map_membership,
            score=score,
            log2fc_threshold=log2fc_threshold,
            extend_pathways=extend_pathways,
            extend_scc_threshold=extend_scc_threshold,
            min_pathway_coverage=min_pathway_coverage,
            informative_reactions=informative,
            excluded_display_pathways=excluded_display_pathways,
        )
    )
    annotate_turnover_map_roles(df, classes, maps)

    if compact_output:
        from pathlib import Path
        from .cells import save_cells

        folder = Path(output_dir) / "supplementary"
        folder.mkdir(exist_ok=True, parents=True)
        for name, table in [
            ("turnover", df),
            ("metabolites", classes),
            ("membership", membership.assign(selection_version=SELECTION_VERSION)),
        ]:
            table.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g")
        save_cells(folder, df, membership, drf_df, pathways_filter)
        return df, rxns_experimental, rxns_control

    output_dir = export_selection_tables(
        df,
        classes,
        membership,
        output_dir,
        tissue,
        criteria=dict(
            scc_threshold=scc_threshold,
            f_glob_min=f_glob_min,
            pair_class="graded",
            minimum_linking_pathways=max(MIN_LINKING_PATHWAYS, min_pathway_coverage),
            selected_pathways=pathways_filter,
            excluded_display_pathways=list(excluded_display_pathways),
            display_linking_scope="passing turnover changes in different reaction sets across pathway groups per heatmap",
            display_reaction_set_scope=(
                "informative DRF reactions" if drf_df is not None else "structural reactions; no DRF table"
            ),
            display_group_score="largest absolute qualifying effect, or largest absolute graded context effect",
            display_context="other graded cells for the displayed metabolites in main pathways",
            display_score=score,
            display_minimum_pathways=max(MIN_LINKING_PATHWAYS, min_pathway_coverage),
            turnover="full_stoichiometric_including_on_off",
            metabolite_switch_scope="all_annotated_pathways_before_exclusions",
            metabolite_switch_zero="exact",
            metabolite_switch_display_filter=True,
        ),
    )
    out_csv = os.path.join(output_dir, f"mcdpfa_full_{tissue}.csv")
    logging.info(f"[{tissue}] mcPFA rows after filtering: {len(df)}")
    logging.info(f"[{tissue}] mcPFA table saved: {out_csv}")
    logging.info(
        f"[{tissue}] mcPFA heatmaps: {int(classes['displayed_linking_metabolite'].sum())} linking metabolites"
    )
    plot_turnover_maps(maps, tissue, output_dir, score, heatmap_paths, heatmap_tables)

    return df, rxns_experimental, rxns_control
