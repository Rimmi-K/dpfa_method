import os
import logging
from pathlib import Path
from shutil import copyfile

import pandas as pd
import numpy as np
import cobra

from .profile_figure import plot_combined_profiles
from .utils.pathway_database import PathwayDatabase
from .utils.io_utils import load_model_any, organize_case_outputs
from .rdpfa.plots import (
    plot_regulation_counts,
    plot_ydev_pages,
    plot_throughput_pages,
    analyze_pathway_flux_difference,
    analyze_exchange_flux_changes,
    rank_pathways_lexicographic,
    rdpfa_page_suffix,
)
from .rdpfa.quality_metrics import (
    load_kegg_pathway_counts,
    compute_quality_metrics,
    save_quality_metrics,
    aggregate_quality_metrics,
    rank_pathways_unique_only,
    compare_pathway_rankings,
    save_ranking_comparison,
    save_ranking_quality,
    aggregate_ranking_quality,
)
from .utils.kegg_pathways import load_kegg_pathway_names
from .rdpfa.pathway_ydev import (
    YDEV_THRESHOLD_DEFAULT,
    compute_pathway_ydev,
    pathway_class_segments,
    pathway_onoff_debug,
    pathway_pages,
    save_pathway_ydev,
    annotate_pathway_selection,
)
from .rdpfa.pathway_throughput import (
    LAMBDA_THRESHOLD_DEFAULT,
    compute_pathway_throughput,
    save_pathway_scores,
    throughput_pages,
)
from .working_values import N_MAX
from .utils.flux_utils import (
    process_models,
    ratio_fluxes,
    create_DRF,
)
from .mcdpfa.core import DEFAULT_EXTEND_SCC_THRESHOLD, DEFAULT_F_GLOB_MIN, analyze_mets_turnover
from .utils.turnover import DEFAULT_SCC_EFFECT
from .utils.cross_comparison import summarize_across_comparisons


def _remove_unwritten_pages(output_dir, file_stem, tissue, suffixes, written_paths):
    written = {Path(path) for path in written_paths}
    for suffix in suffixes:
        path = Path(output_dir) / "plots" / f"{file_stem}_{tissue}{suffix}.png"
        if path not in written:
            path.unlink(missing_ok=True)


def pathways_below_min_reactions(pathway_db, pathway_merging, min_reactions, model_reactions):
    """Pathways r-DPFA does not rank because they have fewer than min_reactions annotated
    reactions present in the models (model_reactions = the reaction ids of the DRF table, i.e. of
    both models; rdpfa.pathway_ydev._pathway_groups); a pathway merged into a group is measured by
    the group. mc-DPFA leaves them out as well, so both modules work on the same pathways."""
    group_of = {old: new for new, olds in (pathway_merging or {}).items() for old in olds}
    model_reactions = set(model_reactions)
    return [
        p
        for p in pathway_db.get_all_pathways()
        if len(
            set(pathway_db.get_reactions_for_pathway_group(group_of.get(p, p), pathway_merging))
            & model_reactions
        )
        < min_reactions
    ]


def run_analysis(
    model,
    control_model,
    experimental_model,
    tissue,
    pathways_csv=None,
    output_dir="results_analysis",
    pathways_filter=None,
    flux_diff_threshold=0.0,
    pathway_db: "PathwayDatabase" = None,
    mc_log2fc_threshold: float = 0.5,
    mc_min_pathway_coverage: int = 1,
    mc_dpfa_min_flux: float = 1e-3,
    secretion_threshold: float = 1e-6,
    pathway_merging: dict = None,
    pathway_filter_mode: str = "none",
    pathway_blacklist: list = None,
    metabolite_shortcuts: dict = None,
    drf_xlim_max: int = None,
    drf_threshold: float = 0.3,
    pathway_ranking_min_reactions: int = 3,
    pathway_ranking_top_k: int = None,
    unique_ranking_top_k: int = 10,
    ydev_threshold: float = YDEV_THRESHOLD_DEFAULT,
    pathways_per_page: int = N_MAX,
    lambda_threshold: float = LAMBDA_THRESHOLD_DEFAULT,
    scores_output_dir: str = None,
    mc_dpfa_metabolite_weighting: str = "specificity",
    mc_dpfa_specificity_a: float = 1.0,
    mc_dpfa_specificity_b: float = -1.0,
    mc_dpfa_score: str = "scc_adj",
    mc_dpfa_scc_threshold: float = DEFAULT_SCC_EFFECT,
    mc_dpfa_f_glob_min: float = DEFAULT_F_GLOB_MIN,
    mc_dpfa_extend_pathways: bool = False,
    mc_dpfa_extend_scc_threshold: float = DEFAULT_EXTEND_SCC_THRESHOLD,
    html_report_enabled: bool = False,
    compact_output: bool = False,
):
    """Rank pathways by Ydev, analyse turnover in selected pathways and write contrast reports."""
    if html_report_enabled:
        from .html_report import export_dpfa_html_report
        from .mcdpfa.core import build_structural_membership

    os.makedirs(output_dir, exist_ok=True)
    supplementary = Path(output_dir) / "supplementary"
    if compact_output:
        supplementary.mkdir(exist_ok=True)

    from contextlib import nullcontext
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() if compact_output else nullcontext(output_dir) as work:
        control, experiment = process_models(control_model, experimental_model, tissue, work)
        ratio_df = ratio_fluxes(control, experiment, os.path.join(work, f"ratio_{tissue}.csv"))
    drf_df = create_DRF(ratio_df, drf_threshold)
    if "reaction_id" in drf_df.columns:
        drf_df["reaction_id"] = drf_df["reaction_id"].astype(str).str.strip()

    model_control = None
    model_experimental = None
    try:
        model_control = load_model_any(control_model)
        model_experimental = load_model_any(experimental_model)
    except Exception as e:
        logging.exception(f"Model loading failed: {e}")

    if pathway_db is None:
        logging.warning(f"[{tissue}] No pathway_db passed in, falling back to hardcoded default path")
        pathway_db = PathwayDatabase("data/models/subsystem_graph")

    # Loaded here (rather than right before their first other use, further down)
    # so drf_<tissue>.csv can carry is_shared/kegg_pathways columns -- whether a
    # reaction is annotated to >1 KEGG pathway (n_r > 1, is_shared) and which
    # KEGG pathway names it's annotated to, both from the SEPARATE, many-to-many
    # kegg_pathways/ graph (the same n_r rdpfa.quality_metrics uses). "Pathways"/"Pathways_list" below come from
    # the MAIN subsystem graph instead, which is close to a strict
    # 1-pathway-per-reaction partition (model.reactions[i].subsystem is a single
    # string) -- multi-pathway reactions essentially never show up there, only
    # in this KEGG graph, hence these as separate columns rather than expecting
    # to see them in Pathways_list's cardinality.
    kegg_pathways_dir = os.path.join(pathway_db.graph_dir, "kegg_pathways")
    kegg_pathway_counts = load_kegg_pathway_counts(kegg_pathways_dir)
    kegg_pathway_names = load_kegg_pathway_names(kegg_pathways_dir)

    merged_df = drf_df.copy()

    def _get_pathways_for_rxn(rxn_id):
        """Get list of pathways for reaction from KEGG database"""
        pathways = pathway_db.get_pathways_for_reaction(rxn_id)
        return pathways if pathways else ["Unknown"]

    merged_df["Pathways_list"] = merged_df["reaction_id"].apply(_get_pathways_for_rxn)
    merged_df["Pathways"] = merged_df["Pathways_list"].apply(lambda lst: "; ".join(lst))

    multi_pathway_rxns = merged_df[merged_df["Pathways_list"].apply(len) > 1]
    if len(multi_pathway_rxns) > 0:
        sample = multi_pathway_rxns.iloc[0]
        logging.info(f"[{tissue}] multi-pathway sample: {sample['reaction_id']} -> {sample['Pathways_list']}")

    for rid in ("GHMT2rm", "GHMT2r"):
        pathways = pathway_db.get_pathways_for_reaction(rid)
        if pathways:
            logging.info(f"[{tissue}] {rid} pathways: {pathways}")

    if pathway_merging:
        from .utils.pathway_utils import apply_pathway_merging_to_list_column

        if "Pathways_list" in merged_df.columns:
            merged_df = apply_pathway_merging_to_list_column(merged_df, pathway_merging, "Pathways_list")
            merged_df["Pathways"] = merged_df["Pathways_list"].apply(lambda lst: "; ".join(lst))

        logging.info(f"[{tissue}] Applied pathway merging to analysis data")
        logging.info(f"[{tissue}] Merged pathways count: {merged_df['Pathways'].nunique()}")

    merged_df["is_shared"] = merged_df["reaction_id"].map(kegg_pathway_counts).fillna(0).astype(int) > 1
    merged_df["kegg_pathways"] = merged_df["reaction_id"].apply(
        lambda rid: "; ".join(kegg_pathway_names.get(rid, []))
    )

    drf_path = supplementary / "drf.csv" if compact_output else Path(output_dir) / f"drf_{tissue}.csv"
    merged_df.drop(columns=["Pathways_list"]).to_csv(drf_path, index=False)

    logging.info(f"\n[{tissue}] Pathways in merged_df: {merged_df['Pathways'].nunique()}")
    logging.info(f"[{tissue}] DRF categories: {merged_df['DRF_category'].value_counts().to_dict()}")

    filter_pathways_list = None

    if pathway_filter_mode == "whitelist" and pathways_filter:
        filter_pathways_list = pathways_filter
        logging.info(f"[{tissue}] Pathway filter: whitelist ({len(filter_pathways_list)} pathways)")
    elif pathway_filter_mode == "blacklist" and pathway_blacklist:
        all_pathways = set()
        if "Pathways" in merged_df.columns:
            all_pathways.update(merged_df["Pathways"].dropna().unique())
        filter_pathways_list = [p for p in all_pathways if p not in pathway_blacklist]
        logging.info(
            f"[{tissue}] Pathway filter: blacklist ({len(pathway_blacklist)} excluded, {len(filter_pathways_list)} remaining)"
        )
    else:
        logging.info(f"[{tissue}] Pathway filter: none (all pathways)")

    allowed_pathways = pathways_filter if pathway_filter_mode == "whitelist" and pathways_filter else None
    excluded_pathways = (
        list(pathway_blacklist) if pathway_filter_mode == "blacklist" and pathway_blacklist else []
    )
    if not compact_output:
        pathway_flux_diff = analyze_pathway_flux_difference(
            merged_df,
            output_dir,
            tissue,
            threshold=flux_diff_threshold if flux_diff_threshold is not None else 0.0,
            excluded_pathways=excluded_pathways,
            allowed_pathways=allowed_pathways,
        )

    ydev_table = compute_pathway_ydev(
        merged_df,
        pathway_db,
        pathway_merging=pathway_merging,
        min_reactions=pathway_ranking_min_reactions,
        ydev_threshold=ydev_threshold,
        allowed_pathways=allowed_pathways,
        excluded_pathways=excluded_pathways,
    )
    ranked_kwargs = dict(
        pathway_merging=pathway_merging,
        min_reactions=pathway_ranking_min_reactions,
        allowed_pathways=allowed_pathways,
        excluded_pathways=excluded_pathways,
    )
    ydev_segments = pathway_class_segments(merged_df, pathway_db, **ranked_kwargs)
    if not compact_output:
        ydev_segments.to_csv(os.path.join(output_dir, f"rdpfa_ydev_segments_{tissue}.csv"), index=False)
        # the chart only: Major and Minor per direction (reds = Increased, blues = Decreased)
        ydev_chart_segments = pathway_class_segments(
            merged_df, pathway_db, split_direction=True, **ranked_kwargs
        )
        # debugging table only -- not read by any score, ranking or selection
        pathway_onoff_debug(merged_df, pathway_db, **ranked_kwargs).to_csv(
            os.path.join(output_dir, f"onoff_debug_{tissue}.csv"), index=False
        )

        # Coverage uses only reactions active in at least one model.
        active = (merged_df["flux_control"] != 0) | (merged_df["flux_experimental"] != 0)
        quality_metrics = compute_quality_metrics(merged_df[active], kegg_pathway_counts)
        save_quality_metrics(quality_metrics, output_dir, tissue)

        # Unique-reaction ranks are diagnostic only.
        ranking_df = rank_pathways_lexicographic(
            merged_df,
            pathway_flux_diff,
            pathway_db,
            pathway_merging=pathway_merging,
            candidate_pathways=None,
            min_reactions=pathway_ranking_min_reactions,
        )
        if not ranking_df.empty:
            keep = ~ranking_df["Pathways"].isin(excluded_pathways)
            if allowed_pathways is not None:
                keep &= ranking_df["Pathways"].isin(allowed_pathways)
            ranking_df = ranking_df[keep].reset_index(drop=True)
        ranking_df.to_csv(
            os.path.join(output_dir, f"pathway_ranking_lexicographic_{tissue}.csv"), index=False
        )
        if not ranking_df.empty:
            ranking_unique_df = rank_pathways_unique_only(
                merged_df,
                kegg_pathway_counts,
                candidate_pathways=ranking_df["Pathways"].tolist(),
            )
            ranking_unique_df.to_csv(
                os.path.join(output_dir, f"pathway_ranking_unique_{tissue}.csv"), index=False
            )
            comparison = compare_pathway_rankings(ranking_df, ranking_unique_df, top_k=unique_ranking_top_k)
            save_ranking_comparison(comparison, output_dir, tissue)
            save_ranking_quality(comparison, output_dir, tissue)

    ydev_table = annotate_pathway_selection(ydev_table, ydev_segments, top_k=pathway_ranking_top_k)
    if not compact_output:
        save_pathway_ydev(ydev_table, output_dir, tissue, ydev_threshold)
        if not ydev_table.empty and pathway_ranking_top_k is not None:
            ydev_table[ydev_table["significant"]].to_csv(
                os.path.join(output_dir, f"rdpfa_summary_all_significant_{tissue}.csv"), index=False
            )
    if compact_output:
        ydev_table.to_csv(supplementary / "pathways.csv", index=False)
    ranking_df_filtered = ydev_table.loc[ydev_table["selected"]]
    ranked_pathway_order = ranking_df_filtered["Pathways"].tolist()
    if ydev_table.empty and filter_pathways_list:
        ranked_pathway_order = filter_pathways_list[:pathway_ranking_top_k]
    covered = set(ydev_table.loc[ydev_table["covered_by"].notna(), "Pathways"])
    if not compact_output:
        ranking_df_filtered.to_csv(os.path.join(output_dir, f"rdpfa_summary_{tissue}.csv"), index=False)
    logging.info(
        f"[{tissue}] Pathway ranking (Y_dev >= {ydev_threshold}): "
        f"{len(ranked_pathway_order)} pathways, {len(covered)} covered by another pathway"
    )

    pathway_pages_list = pathway_pages(ydev_table, ranked_pathway_order) if ranked_pathway_order else []

    mcdpfa_df, mcdpfa_rxns_experimental, mcdpfa_rxns_control = None, None, None
    heatmap_paths = []
    heatmap_tables = []
    try:
        if model_control is None or model_experimental is None:
            raise RuntimeError("Models are not loaded")
        # Use the same pathway exclusions for turnover and structural membership.
        mc_exclusions = (
            ("Unknown",)
            + tuple(excluded_pathways)
            + tuple(
                pathways_below_min_reactions(
                    pathway_db, pathway_merging, pathway_ranking_min_reactions, merged_df["reaction_id"]
                )
            )
        )
        mcdpfa_df, mcdpfa_rxns_experimental, mcdpfa_rxns_control = analyze_mets_turnover(
            model=model,
            model_experimental=model_experimental,
            model_control=model_control,
            pathway_db=pathway_db,
            output_dir=output_dir,
            tissue=tissue,
            exclude_subsystems=mc_exclusions,
            log2fc_threshold=mc_log2fc_threshold,
            min_flux=mc_dpfa_min_flux,
            pathways_filter=ranked_pathway_order,
            min_pathway_coverage=mc_min_pathway_coverage,
            merge_compartments=True,
            metabolite_shortcuts=metabolite_shortcuts,
            pathway_merging=pathway_merging,
            metabolite_weighting=mc_dpfa_metabolite_weighting,
            drf_df=drf_df,
            specificity_a=mc_dpfa_specificity_a,
            specificity_b=mc_dpfa_specificity_b,
            score=mc_dpfa_score,
            scc_threshold=mc_dpfa_scc_threshold,
            f_glob_min=mc_dpfa_f_glob_min,
            extend_pathways=mc_dpfa_extend_pathways,
            extend_scc_threshold=mc_dpfa_extend_scc_threshold,
            pathway_pages=[list(ranked_pathway_order)] if ranked_pathway_order else [],
            heatmap_paths=heatmap_paths,
            heatmap_tables=heatmap_tables,
            compact_output=compact_output,
        )
    except Exception as e:
        logging.exception(f"Metabolite turnover analysis failed: {e}")
        if html_report_enabled or compact_output:
            raise

    if html_report_enabled:
        membership = build_structural_membership(
            model_control,
            model_experimental,
            pathway_db.get_pathways_for_reaction,
            pathways_filter=ydev_table["Pathways"],
            excluded_pathways=mc_exclusions,
            pathway_merging=pathway_merging,
        )
        report_path = export_dpfa_html_report(
            ydev_table,
            merged_df,
            mcdpfa_df,
            os.path.join(output_dir, "report.html"),
            contrast=os.path.basename(os.path.normpath(output_dir)).replace("_vs_", " vs. "),
            membership=membership,
            ydev_threshold=ydev_threshold,
            scc_threshold=mc_dpfa_scc_threshold,
            f_glob_min=mc_dpfa_f_glob_min,
            min_linking_pathways=mc_min_pathway_coverage,
        )
        logging.info(f"[{tissue}] Interactive DPFA report saved: {report_path}")

    if compact_output:
        return

    state_paths = []
    for page_number, page in enumerate(pathway_pages_list or [ranked_pathway_order], start=1):
        state_path = plot_regulation_counts(
            merged_df,
            output_dir,
            tissue,
            pathways_filter=page,
            pathway_flux_diff=pathway_flux_diff,
            xlim=(0, drf_xlim_max) if drf_xlim_max else None,
            file_suffix=rdpfa_page_suffix(page_number),
            covered_pathways=covered,
        )
        if state_path:
            state_paths.append(state_path)
    redistribution_paths = plot_ydev_pages(
        ydev_chart_segments,
        pathway_pages_list,
        output_dir,
        tissue,
        ydev_threshold=ydev_threshold,
        covered_pathways=covered,
    )
    suffixes = ("", "_additional")
    _remove_unwritten_pages(output_dir, "rdpfa_state", tissue, suffixes, state_paths)
    _remove_unwritten_pages(output_dir, "rdpfa_redistr", tissue, suffixes, redistribution_paths)
    plots_dir = Path(output_dir) / "plots"
    standalone_map = plots_dir / f"mcdpfa_{tissue}.png"
    if heatmap_paths:
        plots_dir.mkdir(parents=True, exist_ok=True)
        copyfile(heatmap_paths[0], standalone_map)
    else:
        standalone_map.unlink(missing_ok=True)

    combined_path = plots_dir / f"dpfa_combined_{tissue}.png"
    if heatmap_tables and (ranked_pathway_order or len(heatmap_tables[0].index)):
        plot_combined_profiles(
            combined_path,
            merged_df,
            ydev_chart_segments,
            ranked_pathway_order or [],
            pathway_flux_diff,
            heatmap_tables[0],
            ydev_threshold=ydev_threshold,
            score=mc_dpfa_score,
            covered_pathways=covered,
        )
    else:
        combined_path.unlink(missing_ok=True)
        logging.info(f"[{tissue}] Combined DPFA plot requires a heatmap matrix")

    # The two scores side by side, each in its own folder with the same files. Lambda_P is
    # computed here from the same DRF table and reads nothing of Y_dev.
    case_name = os.path.basename(os.path.normpath(output_dir))

    def _score_dir(name):
        return (
            os.path.join(scores_output_dir, name, case_name)
            if scores_output_dir
            else os.path.join(output_dir, name)
        )

    remodeling_dir, throughput_dir = _score_dir("dpfa_remodeling"), _score_dir("dpfa_throughput")
    save_pathway_scores(ydev_table, remodeling_dir, tissue)
    remodeling_paths = plot_ydev_pages(
        ydev_chart_segments,
        pathway_pages(ydev_table),
        remodeling_dir,
        tissue,
        ydev_threshold=ydev_threshold,
        file_stem="pathway_scores",
        covered_pathways=covered,
    )
    _remove_unwritten_pages(remodeling_dir, "pathway_scores", tissue, ("_page1", "_page2"), remodeling_paths)
    throughput_table = compute_pathway_throughput(
        merged_df, pathway_db, lambda_threshold=lambda_threshold, n_max=pathways_per_page, **ranked_kwargs
    )
    save_pathway_scores(throughput_table, throughput_dir, tissue)
    plot_throughput_pages(
        throughput_table,
        throughput_pages(throughput_table, pathways_per_page),
        throughput_dir,
        tissue,
        lambda_threshold=lambda_threshold,
    )
    plot_throughput_pages(
        throughput_table,
        throughput_pages(throughput_table, pathways_per_page, by="Delta_F"),
        throughput_dir,
        tissue,
        file_stem="pathway_scores_deltaF",
        value="Delta_F",
    )

    # Tidy the case folder: keep only plots/, supplementary/, and the two
    # canonical per-case outputs at the top level; everything else this run wrote
    # into output_dir (drf_/ratio_/control_model_/quality_metrics_
    # etc.) moves into supplementary/.
    organize_case_outputs(
        output_dir,
        keep_filenames={
            "dpfa_report.html",
            f"mcdpfa_filtered_{tissue}.csv",
            f"rdpfa_summary_{tissue}.csv",
        },
    )


def main():
    import argparse

    from .config_loader import load_config

    parser = argparse.ArgumentParser(description="Run differential pathway flux analysis (DPFA)")
    parser.add_argument(
        "config",
        nargs="?",
        default="input_parameters.yaml",
        help="Path to YAML configuration file (default: input_parameters.yaml)",
    )
    parser.add_argument(
        "--html-report", action="store_true", help="Write an interactive report.html for each contrast"
    )
    parser.add_argument("--verbose", action="store_true", help="Show detailed progress on stderr")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")

    logging.info("=" * 70)
    logging.info("STARTING METABOLIC FLUX ANALYSIS")
    logging.info("=" * 70)

    config_path = args.config
    try:
        config = load_config(config_path)
        config.validate()
        logging.info(f"Loaded configuration from {config_path}")
    except FileNotFoundError:
        logging.error(f"ERROR: Configuration file not found {config_path}")
        logging.error(f"Please create {config_path} or pass a valid config path as an argument")
        raise
    except Exception as e:
        logging.error(f"ERROR: Configuration file - {e}")
        raise

    base_model_path = config.get_base_model_path()
    model = cobra.io.read_sbml_model(base_model_path)

    pathway_db_path = config.get_pathway_database_path()
    pathway_db = PathwayDatabase(pathway_db_path)
    all_pathways = pathway_db.get_all_pathways(exclude_empty=True)

    tissue_configs = config.get_tissue_configs()
    logging.info(f"Processing {len(tissue_configs)} tissues: {[t['tissue'] for t in tissue_configs]}")

    flux_diff_thr = config.analysis.get("flux_diff_threshold")
    secretion_thr = config.analysis.get("secretion_threshold")
    drf_threshold = config.analysis.get("drf_threshold")
    mc_log2fc_thr = config.analysis.get("mc_dpfa_log2fc_threshold", 0.5)
    mc_min_pathway_coverage = config.analysis.get("mc_dpfa_min_pathway_coverage", 1)
    mc_dpfa_min_flux = config.analysis.get("mc_dpfa_min_flux", 1e-3)
    pathway_ranking_min_reactions = config.analysis.get("pathway_ranking_min_reactions", 3)
    pathway_ranking_top_k = config.analysis.get("pathway_ranking_top_k")
    unique_ranking_top_k = config.analysis.get("unique_ranking_top_k", 10)
    ydev_threshold = config.analysis.get("ydev_threshold", YDEV_THRESHOLD_DEFAULT)
    pathways_per_page = config.analysis.get("pathways_per_page", N_MAX)
    lambda_threshold = config.analysis.get("lambda_threshold", LAMBDA_THRESHOLD_DEFAULT)
    mc_dpfa_metabolite_weighting = config.analysis.get("mc_dpfa_metabolite_weighting", "specificity")
    mc_dpfa_specificity_a = config.analysis.get("mc_dpfa_specificity_a", 1.0)
    mc_dpfa_specificity_b = config.analysis.get("mc_dpfa_specificity_b", -1.0)
    mc_dpfa_score = config.analysis.get("mc_dpfa_score", "scc_adj")
    mc_dpfa_scc_threshold = config.analysis.get("mc_dpfa_scc_threshold", DEFAULT_SCC_EFFECT)
    mc_dpfa_f_glob_min = config.analysis.get("mc_dpfa_f_glob_min", DEFAULT_F_GLOB_MIN)
    mc_dpfa_extend_pathways = config.analysis.get("mc_dpfa_extend_pathways", False)
    mc_dpfa_extend_scc_threshold = config.analysis.get(
        "mc_dpfa_extend_scc_threshold", DEFAULT_EXTEND_SCC_THRESHOLD
    )

    metabolite_shortcuts = config.get_metabolite_name_shortcuts()
    drf_xlim_max = config.visualization.get("drf_xlim_max")

    filter_mode = config.pathway_filter.get("mode", "none")
    if filter_mode == "whitelist":
        whitelist = config.pathway_filter.get("whitelist", [])
        logging.info(f"  - Whitelist: {len(whitelist)} pathways")
    elif filter_mode == "blacklist":
        blacklist = config.pathway_filter.get("blacklist", [])
        logging.info(f"  - Blacklist: {len(blacklist)} pathways")

    compact = config.analysis.get("compact_output", False)
    for cfg in tissue_configs:
        tissue = cfg["tissue"]
        print(f"DPFA · {tissue}", flush=True)

        run_analysis(
            model=model,
            control_model=cfg["control_model"],
            experimental_model=cfg["experimental_model"],
            tissue=tissue,
            flux_diff_threshold=flux_diff_thr,
            output_dir=cfg.get("output_dir"),
            secretion_threshold=secretion_thr,
            pathway_db=pathway_db,
            mc_log2fc_threshold=mc_log2fc_thr,
            mc_min_pathway_coverage=mc_min_pathway_coverage,
            mc_dpfa_min_flux=mc_dpfa_min_flux,
            pathway_merging=config.pathway_merging,
            pathway_filter_mode=filter_mode,
            pathways_filter=config.pathway_filter.get("whitelist") if filter_mode == "whitelist" else None,
            pathway_blacklist=config.pathway_filter.get("blacklist") if filter_mode == "blacklist" else None,
            metabolite_shortcuts=metabolite_shortcuts,
            drf_xlim_max=drf_xlim_max,
            drf_threshold=drf_threshold,
            pathway_ranking_min_reactions=pathway_ranking_min_reactions,
            pathway_ranking_top_k=pathway_ranking_top_k,
            unique_ranking_top_k=unique_ranking_top_k,
            ydev_threshold=ydev_threshold,
            pathways_per_page=pathways_per_page,
            lambda_threshold=lambda_threshold,
            scores_output_dir=config.get_base_output_dir(),
            mc_dpfa_metabolite_weighting=mc_dpfa_metabolite_weighting,
            mc_dpfa_specificity_a=mc_dpfa_specificity_a,
            mc_dpfa_specificity_b=mc_dpfa_specificity_b,
            mc_dpfa_score=mc_dpfa_score,
            mc_dpfa_scc_threshold=mc_dpfa_scc_threshold,
            mc_dpfa_f_glob_min=mc_dpfa_f_glob_min,
            mc_dpfa_extend_pathways=mc_dpfa_extend_pathways,
            mc_dpfa_extend_scc_threshold=mc_dpfa_extend_scc_threshold,
            compact_output=compact,
            html_report_enabled=args.html_report or config.analysis.get("html_report_enabled", False),
        )

    if compact:
        return

    base_output_dir = config.get_base_output_dir()

    analyze_exchange_flux_changes(tissue_configs, model, output_dir=base_output_dir)
    aggregate_quality_metrics(tissue_configs, output_dir=base_output_dir)
    aggregate_ranking_quality(tissue_configs, output_dir=base_output_dir)
    # One view over all comparisons: Y_dev and signed SCC_adj per pathway x comparison, and the
    # On/Off switches specific to a comparison (utils.cross_comparison).
    if config.analysis.get("cross_comparison", True):
        try:
            summarize_across_comparisons(
                tissue_configs,
                base_output_dir,
                ydev_threshold=ydev_threshold,
                max_shared_switches=config.analysis.get("cross_comparison_max_shared_switches", 2),
            )
        except Exception as e:
            logging.exception(f"Cross-comparison summary failed: {e}")


if __name__ == "__main__":
    main()
