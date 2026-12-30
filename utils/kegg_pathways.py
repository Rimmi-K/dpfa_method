"""Read KEGG pathway memberships for reaction overlap diagnostics."""

import logging
import os
from typing import Dict, List

import pandas as pd


def load_kegg_pathway_names(kegg_pathways_dir: str) -> Dict[str, List[str]]:
    """
    reaction_id -> sorted list of KEGG pathway *names* (not ids), from
    <kegg_pathways_dir>/{nodes,edges}.csv -- the same graph
    rdpfa.quality_metrics.load_kegg_pathway_counts() reads to build n_r, but returning
    the human-readable pathway names (nodes.csv's "name" column for kegg_pathway-type
    nodes) instead of just a count.
    Reactions absent from the graph, or present with zero kegg_pathway edges, don't
    appear in the returned dict (treat with .get(rxn_id, [])). Returns {} (with a
    warning) if the graph doesn't exist, same fallback as load_kegg_pathway_counts().
    """
    nodes_path = os.path.join(kegg_pathways_dir, "nodes.csv")
    edges_path = os.path.join(kegg_pathways_dir, "edges.csv")
    if not os.path.exists(nodes_path) or not os.path.exists(edges_path):
        logging.warning(
            f"KEGG-mapping pathway graph not found at {kegg_pathways_dir} -- "
            "pathway-name lookups will be empty (run `python -m "
            "dpfa.subsystem_matrix` with xref_db_path/reaction_txt_path configured to "
            "enable them)"
        )
        return {}

    nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
    edges = pd.read_csv(edges_path, dtype=str).fillna("")

    kegg_pathway_names = nodes.loc[nodes["type"] == "kegg_pathway"].set_index("id")["name"]
    part_of = edges[
        (edges["relation"] == "PART_OF") & edges["target"].isin(kegg_pathway_names.index)
    ]
    grouped = part_of.groupby("source")["target"].apply(
        lambda targets: sorted(kegg_pathway_names.loc[t] for t in targets)
    )
    return grouped.to_dict()
