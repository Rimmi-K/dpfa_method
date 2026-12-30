"""
Entry point for building the subsystem/pathway/domain graph (nodes.csv + edges.csv)
from a GSM, for manual curation in Cytoscape ahead of DPFA analysis.

Usage:
    python -m dpfa.subsystem_matrix [config.yaml]
    python -m dpfa.subsystem_matrix [config.yaml] --force   # also overwrite curated/

Reads the `subsystem_matrix_build` section of the given YAML config (same file
format as dpfa.analysis) and writes the subsystem/pathway/domain graph to
subsystem_matrix_build.output_dir (falls back to paths.pathway_database, then to
data/subsystem_graphs/<model_stem>/) as two files:

    <output_dir>/generated/{nodes,edges}.csv  -- always (re)written from the model,
                                                  safe to regenerate any time
    <output_dir>/{nodes,edges}.csv            -- the curated graph: seeded from
                                                  generated/ once, then left alone so
                                                  re-running this script never clobbers
                                                  manual Cytoscape edits (--force to
                                                  overwrite anyway)
    <output_dir>/reactions_to_review.csv      -- always regenerated: reactions in
                                                  >= subsystem_matrix_build.
                                                  multi_pathway_review_threshold
                                                  (default 3) pathways, a shortlist for
                                                  the "explore overlap" curation step

If xref.db/reaction.txt are available (see below), a second, independent long table
of each reaction's *real* KEGG pathway memberships (not the model's single subsystem
label -- a reaction can belong to several genuine KEGG pathways at once) is written
the same generated/curated way to <output_dir>/kegg_pathways/. Global/overview KEGG
maps (map01100 Metabolic pathways, 01110, 01120, 01200 Carbon metabolism, ... -- the
KEGG BRITE "Global and overview maps" domain) are excluded from both this table and
the subsystem graph's domain matching, since they aggregate reactions from unrelated
pathways and aren't informative groupings.

Pipeline:
    1. Import <output_dir>/generated/{nodes,edges}.csv (or, on a first run, the
       already-seeded <output_dir>/{nodes,edges}.csv) into Cytoscape -- and, separately,
       <output_dir>/kegg_pathways/{nodes,edges}.csv if you want to cross-reference
       against KEGG's own pathway assignment.
    2. Curate by hand: add/remove edges, add node properties, assign/fix `domain`
       on pathway nodes the automatic KEGG/fuzzy matching missed, explore overlap.
    3. Export the edited tables from Cytoscape back to <output_dir>/{nodes,edges}.csv,
       overwriting the seeded copy.

utils.pathway_database.PathwayDatabase reads <output_dir> (set as paths.pathway_database
in the main DPFA config) directly, so the curated graph is picked up by mc-DPFA/r-DPFA
without further configuration. kegg_pathways/ is not read by PathwayDatabase --
it's a curation/exploration aid, not an analysis input.

Optional flux column on reaction nodes (see flux_annotate.py), off by default:
    subsystem_matrix_build.flux_csv: "path/to/reaction_id,flux.csv"  -- e.g. one of the
        control_model_<tissue>.csv / experimental_model_<tissue>.csv files
        utils.flux_utils.process_models() writes for a specific tissue comparison
    subsystem_matrix_build.include_flux: true  -- solve FBA on the build model itself
        instead (ignored if flux_csv is set)
"""

import argparse
import logging
import os
import shutil

import cobra

from ..config_loader import load_config
from .core import find_multi_pathway_reactions
from .pipeline import build_graph


def _load_model(model_path: str):
    if model_path.lower().endswith((".xml", ".sbml")):
        return cobra.io.read_sbml_model(model_path)
    if model_path.lower().endswith(".json"):
        return cobra.io.load_json_model(model_path)
    raise ValueError(f"Unrecognized model file extension: {model_path}")


def _default_output_dir(model_path: str) -> str:
    stem = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join("data", "subsystem_graphs", stem)


def _write_generated_and_curated(nodes, edges, output_dir: str, force: bool, summary: str, label: str) -> None:
    """
    Write nodes/edges to <output_dir>/generated/ (always overwritten) and, unless a
    curated copy already exists at <output_dir>/ (or force=True), seed <output_dir>/
    from it too -- the same generated-vs-curated protection for every graph this
    module writes (see module docstring).
    """
    generated_dir = os.path.join(output_dir, "generated")
    os.makedirs(generated_dir, exist_ok=True)
    generated_nodes = os.path.join(generated_dir, "nodes.csv")
    generated_edges = os.path.join(generated_dir, "edges.csv")
    nodes.to_csv(generated_nodes, index=False)
    edges.to_csv(generated_edges, index=False)
    logging.info(f"Generated {label}: {summary} -> {generated_dir}")

    curated_nodes = os.path.join(output_dir, "nodes.csv")
    curated_edges = os.path.join(output_dir, "edges.csv")
    curated_exists = os.path.exists(curated_nodes) and os.path.exists(curated_edges)

    if curated_exists and not force:
        logging.info(
            f"Curated {label} already exists at {output_dir} -- left untouched. "
            f"(Re-import {generated_dir} into Cytoscape if you want to redo curation from "
            f"scratch, or pass --force to overwrite {output_dir} with the fresh generated graph.)"
        )
        return

    shutil.copyfile(generated_nodes, curated_nodes)
    shutil.copyfile(generated_edges, curated_edges)
    logging.info(
        ("Overwrote" if curated_exists else "Seeded")
        + f" curated {label} -> {output_dir}\n"
        "Next: import into Cytoscape, curate (add/remove edges, assign missing domains, "
        f"explore overlap), then export the edited tables back to {curated_nodes} / {curated_edges}."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build the subsystem/pathway/domain graph (nodes.csv + edges.csv) from a GSM"
    )
    parser.add_argument("config", nargs="?", default="input_parameters.yaml",
                        help="Path to YAML configuration file (default: input_parameters.yaml)")
    parser.add_argument("--force", action="store_true",
                         help="Also overwrite the curated {nodes,edges}.csv, discarding any "
                              "Cytoscape edits (by default only generated/ is regenerated)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = load_config(args.config)
    build_cfg = config.get_subsystem_matrix_build_config()
    if not build_cfg:
        raise ValueError(f"No 'subsystem_matrix_build' section found in {args.config}")

    model_path = build_cfg.get("model_path") or config.get_base_model_path()
    if not model_path:
        raise ValueError("subsystem_matrix_build.model_path (or paths.base_model) is required")

    output_dir = (
        build_cfg.get("output_dir")
        or config.get_pathway_database_path()
        or _default_output_dir(model_path)
    )

    module_dir = os.path.dirname(os.path.abspath(__file__))
    br08901_path = build_cfg.get("br08901_path") or os.path.join(module_dir, "br08901.json")
    if not os.path.exists(br08901_path):
        raise ValueError(f"KEGG BRITE domain hierarchy not found: {br08901_path}")

    xref_db_path = build_cfg.get("xref_db_path") or os.path.join(module_dir, "xref.db")
    reaction_txt_path = build_cfg.get("reaction_txt_path") or os.path.join(module_dir, "reaction.txt")
    if not (os.path.exists(xref_db_path) and os.path.exists(reaction_txt_path)):
        logging.warning(
            f"xref.db/reaction.txt not found next to {module_dir} -- skipping KEGG-ID "
            "enrichment, pathway domains will come from fuzzy name matching only"
        )
        xref_db_path = reaction_txt_path = None

    logging.info(f"Loading model: {model_path}")
    model = _load_model(model_path)
    logging.info(f"Model loaded: {len(model.reactions)} reactions, {len(model.metabolites)} metabolites")

    nodes, edges, kegg_pw_nodes, kegg_pw_edges, stats = build_graph(
        model,
        br08901_path=br08901_path,
        reaction_subsystem_fixes=build_cfg.get("reaction_subsystem_fixes"),
        subsystem_normalization=build_cfg.get("subsystem_normalization"),
        subsystems_to_remove=build_cfg.get("subsystems_to_remove"),
        transport_categories=build_cfg.get("transport_categories"),
        xref_db_path=xref_db_path,
        reaction_txt_path=reaction_txt_path,
        fuzzy_domain_threshold=build_cfg.get("fuzzy_domain_threshold", 0.6),
    )

    flux_csv = build_cfg.get("flux_csv")
    if flux_csv:
        from .flux_annotate import add_flux_column, flux_from_csv
        nodes = add_flux_column(nodes, flux_from_csv(flux_csv))
        logging.info(f"Added flux column from {flux_csv}")
    elif build_cfg.get("include_flux"):
        from .flux_annotate import add_flux_column, flux_from_model
        logging.info("Solving FBA on the build model for the flux column...")
        nodes = add_flux_column(nodes, flux_from_model(model))
        logging.info("Added flux column from the build model's FBA solution")

    n_pathways = (nodes["type"] == "pathway").sum()
    n_domains = (nodes["type"] == "domain").sum()
    logging.info(f"Stats: {stats}")

    review_threshold = build_cfg.get("multi_pathway_review_threshold", 3)
    review_path = os.path.join(output_dir, "reactions_to_review.csv")
    review_df = find_multi_pathway_reactions(nodes, edges, min_pathways=review_threshold)
    os.makedirs(output_dir, exist_ok=True)
    review_df.to_csv(review_path, index=False)
    logging.info(
        f"{len(review_df)} reactions in >= {review_threshold} pathways -> {review_path} "
        "(always regenerated; review these in Cytoscape)"
    )

    _write_generated_and_curated(
        nodes, edges, output_dir, force=args.force,
        summary=f"{len(nodes)} nodes ({len(model.reactions)} reactions, {n_pathways} pathways, "
                f"{n_domains} domains), {len(edges)} edges",
        label="graph",
    )

    if not kegg_pw_nodes.empty:
        n_kegg_pathways = (kegg_pw_nodes["type"] == "kegg_pathway").sum()
        kegg_output_dir = os.path.join(output_dir, "kegg_pathways")
        _write_generated_and_curated(
            kegg_pw_nodes, kegg_pw_edges, kegg_output_dir, force=args.force,
            summary=f"{len(kegg_pw_nodes)} nodes ({n_kegg_pathways} KEGG pathways, "
                    "overview/global maps excluded), "
                    f"{len(kegg_pw_edges)} edges",
            label="KEGG-mapping pathway graph",
        )
    elif xref_db_path and reaction_txt_path:
        logging.info("No reactions resolved to a KEGG pathway -- skipping kegg_pathways/ output")


if __name__ == "__main__":
    main()
