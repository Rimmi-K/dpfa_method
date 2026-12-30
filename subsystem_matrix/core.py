"""
Graph-building primitives for the subsystem/pathway/domain long-table graph
(nodes.csv + edges.csv) consumed by utils.pathway_database.PathwayDatabase.

Used by pipeline.build_graph(), in this order:
  1. normalize_subsystems()          -- optional per-reaction fixes, name normalization,
                                         and removal of generic/non-informative labels
  2. build_reaction_pathway_tables() -- reaction + pathway nodes and PART_OF edges from
                                         the (now normalized) model.reactions[i].subsystem
  3. add_transport_pathways()        -- optional: add extra pathway nodes for transport
                                         reactions grouped by compartment pair

KEGG enrichment and domain assignment (which need br08901.json and optionally
xref.db/reaction.txt) live in kegg_enrich.py / domain.py; pipeline.py wires
everything together.

find_multi_pathway_reactions() is a standalone diagnostic (not part of build_graph()):
flags reactions in more pathways than expected for manual review -- see __main__.py's
reactions_to_review.csv output.

All curation rules are passed in by the caller (normally sourced from a config's
subsystem_matrix_build section) rather than hardcoded, so the same code works for
any GSM regardless of organism, ID convention, or compartment layout.
"""

import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd
from cobra import Model

NODE_COLUMNS = ["id", "type", "name", "domain"]
EDGE_COLUMNS = ["source", "target", "relation"]


def normalize_subsystems(
    model: Model,
    reaction_subsystem_fixes: Optional[Dict[str, str]] = None,
    subsystem_normalization: Optional[Dict[str, str]] = None,
    subsystems_to_remove: Optional[Iterable[str]] = None,
) -> Dict[str, int]:
    """
    Mutate model.reactions[i].subsystem in place:
      - assign reaction_subsystem_fixes[rxn.id] to reactions with no subsystem
      - rename any subsystem_normalization[old] -> new (merges spelling/naming variants)
      - drop any subsystem listed in subsystems_to_remove

    Returns counts: fixed_empty, normalized, removed, changed, unchanged.
    """
    fixes = reaction_subsystem_fixes or {}
    normalization = subsystem_normalization or {}
    remove = set(subsystems_to_remove or [])

    stats = {"fixed_empty": 0, "normalized": 0, "removed": 0, "changed": 0, "unchanged": 0}

    for rxn in model.reactions:
        original = rxn.subsystem
        touched = False

        if not rxn.subsystem or rxn.subsystem == "Unassigned":
            if rxn.id in fixes:
                rxn.subsystem = fixes[rxn.id]
                stats["fixed_empty"] += 1
            else:
                rxn.subsystem = ""
                stats["removed"] += 1
            touched = True

        if rxn.subsystem:
            parts = [s.strip() for s in rxn.subsystem.split(";")]
            normalized = []
            for sub in parts:
                if not sub:
                    continue
                if sub in remove:
                    stats["removed"] += 1
                    touched = True
                elif sub in normalization:
                    normalized.append(normalization[sub])
                    stats["normalized"] += 1
                    touched = True
                else:
                    normalized.append(sub)
            rxn.subsystem = "; ".join(dict.fromkeys(normalized))

        if touched or rxn.subsystem != original:
            stats["changed"] += 1
        else:
            stats["unchanged"] += 1

    return stats


def _slug(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def _unique_id(base: str, used_ids: Set[str]) -> str:
    candidate = base
    n = 2
    while candidate in used_ids:
        candidate = f"{base}_{n}"
        n += 1
    return candidate


def _empty_nodes() -> pd.DataFrame:
    return pd.DataFrame(columns=NODE_COLUMNS)


def _empty_edges() -> pd.DataFrame:
    return pd.DataFrame(columns=EDGE_COLUMNS)


def build_reaction_pathway_tables(model: Model) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Long-table nodes/edges built from model.reactions[i].subsystem (';'-separated),
    normally called after normalize_subsystems():
      nodes: id, type ("reaction"/"pathway"), name, domain (blank at this stage)
      edges: source, target, relation="PART_OF"  (reaction -> pathway)
    """
    node_rows = []
    edge_rows = []
    used_ids: Set[str] = set()
    pathway_id_by_name: Dict[str, str] = {}

    for rxn in model.reactions:
        used_ids.add(rxn.id)
        node_rows.append({"id": rxn.id, "type": "reaction", "name": rxn.name or rxn.id, "domain": ""})

    for rxn in model.reactions:
        subs = {s.strip() for s in rxn.subsystem.split(";")} if rxn.subsystem else set()
        subs.discard("")
        for sub in subs:
            pw_id = pathway_id_by_name.get(sub)
            if pw_id is None:
                pw_id = _unique_id(f"P_{_slug(sub)}", used_ids)
                used_ids.add(pw_id)
                pathway_id_by_name[sub] = pw_id
                node_rows.append({"id": pw_id, "type": "pathway", "name": sub, "domain": ""})
            edge_rows.append({"source": rxn.id, "target": pw_id, "relation": "PART_OF"})

    nodes = pd.DataFrame(node_rows, columns=NODE_COLUMNS) if node_rows else _empty_nodes()
    edges = pd.DataFrame(edge_rows, columns=EDGE_COLUMNS) if edge_rows else _empty_edges()
    return nodes, edges


def _reaction_compartments(reaction) -> Set[str]:
    return {met.compartment for met in reaction.metabolites}


def add_transport_pathways(
    model: Model,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    transport_categories: Optional[Dict[str, List[str]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Add one pathway node per transport_categories entry ({category_name: [compartment_a,
    compartment_b]}), with a PART_OF edge from every reaction whose metabolites span
    that compartment pair. A reaction matches at most one category (first match in
    dict order wins, mirroring the original per-reaction classification).

    Returns (nodes, edges, reaction_ids_not_matched_by_any_category). If
    transport_categories is empty, the tables are returned unchanged and the third
    element is [].
    """
    if not transport_categories:
        return nodes, edges, []

    used_ids: Set[str] = set(nodes["id"]) if not nodes.empty else set()
    category_id: Dict[str, str] = {}
    new_node_rows = []
    new_edge_rows = []
    unclassified: List[str] = []

    for rxn in model.reactions:
        compartments = _reaction_compartments(rxn)
        category = next(
            (cat for cat, required in transport_categories.items()
             if set(required).issubset(compartments)),
            None,
        )
        if category is None:
            unclassified.append(rxn.id)
            continue

        pw_id = category_id.get(category)
        if pw_id is None:
            pw_id = _unique_id(f"P_{_slug(category)}", used_ids)
            used_ids.add(pw_id)
            category_id[category] = pw_id
            new_node_rows.append({"id": pw_id, "type": "pathway", "name": category, "domain": ""})
        new_edge_rows.append({"source": rxn.id, "target": pw_id, "relation": "PART_OF"})

    if new_node_rows:
        nodes = pd.concat([nodes, pd.DataFrame(new_node_rows, columns=NODE_COLUMNS)], ignore_index=True)
    if new_edge_rows:
        edges = pd.concat([edges, pd.DataFrame(new_edge_rows, columns=EDGE_COLUMNS)], ignore_index=True)

    return nodes, edges, unclassified


def find_multi_pathway_reactions(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    min_pathways: int = 3,
) -> pd.DataFrame:
    """
    Reactions with PART_OF edges to >= min_pathways pathway nodes -- candidates for
    manual review in Cytoscape (ambiguous/overlapping subsystem assignment, a
    reaction_subsystem_fixes/subsystem_normalization rule that over-merged, etc.).
    Sorted by n_pathways descending. Columns: id, name, n_pathways, pathways
    (semicolon-joined pathway names).
    """
    pathway_rows = nodes[nodes["type"] == "pathway"]
    pathway_ids = set(pathway_rows["id"])
    pathway_name_by_id = dict(zip(pathway_rows["id"], pathway_rows["name"]))

    reaction_rows = nodes[nodes["type"] == "reaction"]
    reaction_name_by_id = dict(zip(reaction_rows["id"], reaction_rows["name"]))

    part_of = edges[(edges["relation"] == "PART_OF") & edges["target"].isin(pathway_ids)]

    rows = []
    for rxn_id, group in part_of.groupby("source"):
        pw_ids = group["target"].tolist()
        if len(pw_ids) < min_pathways:
            continue
        pw_names = sorted(pathway_name_by_id[pw_id] for pw_id in pw_ids)
        rows.append({
            "id": rxn_id,
            "name": reaction_name_by_id.get(rxn_id, rxn_id),
            "n_pathways": len(pw_ids),
            "pathways": "; ".join(pw_names),
        })

    rows.sort(key=lambda r: r["n_pathways"], reverse=True)
    return pd.DataFrame(rows, columns=["id", "name", "n_pathways", "pathways"])
