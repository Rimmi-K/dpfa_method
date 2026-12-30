"""
End-to-end pipeline: GSM -> (nodes.csv, edges.csv) long-table subsystem/pathway/domain
graph, staged for manual curation in Cytoscape before it's consumed by
utils.pathway_database.PathwayDatabase. Driven by __main__.py.

  1. core.normalize_subsystems()          -- clean up model.reactions[i].subsystem in place
  2. core.build_reaction_pathway_tables()  -- reaction/pathway nodes + PART_OF edges from subsystem
  3. core.add_transport_pathways()         -- optional extra pathway nodes for transport reactions
  4. enrich_with_kegg()                    -- optional: resolve each pathway's KEGG map id via
                                               xref.db + reaction.txt (majority vote over its
                                               member reactions' KEGG reaction ids, overview/global
                                               maps excluded so they can't win the vote)
  5. assign_domains()                      -- domain.py: look up each pathway's domain in
                                               br08901.json by its KEGG map id if step 4 resolved
                                               one ("exact"), else by fuzzy name match ("fuzzy"),
                                               else leave domain="" for manual assignment in
                                               Cytoscape; appends domain nodes + PART_OF_DOMAIN edges

build_kegg_pathway_graph() builds a second, independent long table (separate from
nodes/edges above): each reaction's *real* KEGG pathway memberships, resolved
directly from its KEGG reaction id rather than from the model's single subsystem
label -- a reaction can genuinely belong to several KEGG pathways at once, which the
subsystem graph's one-pathway-per-reaction-per-subsystem model can't represent.
Global/overview maps (KEGG BRITE "Global and overview maps" domain) are excluded
here too. __main__.py writes it to its own kegg_pathways/ output, for separate
Cytoscape import/curation.

Everything after this (adding/removing edges, fixing mismatched domains, exploring
pathway overlap) is manual curation in Cytoscape -- see __main__.py's generated/
vs. curated output split.
"""

from collections import Counter
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd
from cobra import Model

from .core import (
    NODE_COLUMNS,
    EDGE_COLUMNS,
    add_transport_pathways,
    build_reaction_pathway_tables,
    normalize_subsystems,
    _empty_edges,
    _empty_nodes,
    _slug,
    _unique_id,
)
from .domain import load_kegg_domains, match_domain_by_name, overview_map_ids
from .kegg_enrich import load_reaction_pathway_map, resolve_kegg_reaction_id_sets


def enrich_with_kegg(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    kegg_reaction_id: Dict[str, Set[str]],
    reaction_pathway_map: Dict[str, Set[str]],
) -> pd.DataFrame:
    """
    Add a `kegg_id` column to nodes: for reaction rows, the resolved KEGG reaction id(s)
    (e.g. "R00200", several joined by ";"); for pathway rows, the KEGG pathway map id (e.g. "00010") most
    common (majority vote) among that pathway's member reactions' KEGG reaction ids
    (via reaction_pathway_map -- caller is expected to have already dropped
    overview/global map ids from it, see build_graph()). Rows that don't resolve
    get "". Only used to anchor each subsystem pathway's *domain* lookup -- the
    actual per-reaction KEGG pathway memberships (many-to-many, unlike this majority
    vote) live in the separate graph from build_kegg_pathway_graph().
    """
    kegg_map_ids_by_reaction = {
        rxn_id: set().union(*(reaction_pathway_map.get(k, set()) for k in kegg_ids))
        for rxn_id, kegg_ids in kegg_reaction_id.items()
    }

    part_of = edges[edges["relation"] == "PART_OF"]
    pathway_kegg_id: Dict[str, str] = {}
    for pw_id, group in part_of.groupby("target"):
        votes = Counter()
        for rxn_id in group["source"]:
            votes.update(kegg_map_ids_by_reaction.get(rxn_id, ()))
        if votes:
            pathway_kegg_id[pw_id] = votes.most_common(1)[0][0]

    nodes = nodes.copy()
    reaction_kegg_ids = {rxn_id: ";".join(sorted(ids)) for rxn_id, ids in kegg_reaction_id.items()}
    nodes["kegg_id"] = nodes["id"].map(reaction_kegg_ids).fillna(nodes["id"].map(pathway_kegg_id)).fillna("")
    return nodes


def build_kegg_pathway_graph(
    reaction_ids: Iterable[str],
    reaction_names: Dict[str, str],
    kegg_reaction_id: Dict[str, Set[str]],
    reaction_pathway_map: Dict[str, Set[str]],
    kegg_domains: Dict[str, Tuple[str, str]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Independent nodes/edges long table: reaction -> real KEGG pathway map ids
    (type="kegg_pathway"), PART_OF edges. Unlike the subsystem graph, a reaction can
    end up with edges to several pathway nodes here even without ever having had a
    multi-value subsystem string -- that's expected, this is KEGG's own (many-to-many)
    pathway assignment, not model.reactions[i].subsystem.

    Pathway node name/domain come straight from br08901 (kegg_domains), so no fuzzy
    matching or "unmatched" case here -- reaction_pathway_map is expected to already
    have overview/global map ids removed (see build_graph()). Reactions with no
    resolved KEGG reaction id get no pathway edges at all (still appear as a lone
    reaction node, for completeness / consistent id space across curation tools).
    """
    used_ids: Set[str] = set(reaction_ids)
    reaction_node_rows = [
        {"id": rxn_id, "type": "reaction", "name": reaction_names.get(rxn_id, rxn_id), "domain": ""}
        for rxn_id in reaction_ids
    ]

    pathway_id_by_map: Dict[str, str] = {}
    pathway_node_rows = []
    edge_rows = []
    for rxn_id in reaction_ids:
        kegg_ids = kegg_reaction_id.get(rxn_id)
        if not kegg_ids:
            continue
        for map_id in sorted(set().union(*(reaction_pathway_map.get(k, set()) for k in kegg_ids))):
            pw_id = pathway_id_by_map.get(map_id)
            if pw_id is None:
                domain_name, pathway_name = kegg_domains.get(map_id, ("", map_id))
                pw_id = _unique_id(f"KP_{map_id}", used_ids)
                used_ids.add(pw_id)
                pathway_id_by_map[map_id] = pw_id
                pathway_node_rows.append(
                    {"id": pw_id, "type": "kegg_pathway", "name": pathway_name or map_id, "domain": domain_name}
                )
            edge_rows.append({"source": rxn_id, "target": pw_id, "relation": "PART_OF"})

    nodes = pd.DataFrame(reaction_node_rows + pathway_node_rows, columns=NODE_COLUMNS) if reaction_node_rows else _empty_nodes()
    edges = pd.DataFrame(edge_rows, columns=EDGE_COLUMNS) if edge_rows else _empty_edges()
    return nodes, edges


def assign_domains(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    br08901_path: str,
    fuzzy_threshold: float = 0.6,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Fill in `domain` for pathway node rows and append domain nodes + PART_OF_DOMAIN
    edges. Returns (nodes, edges, {"exact": n, "fuzzy": n, "unmatched": n})."""
    kegg_domains = load_kegg_domains(br08901_path)

    nodes = nodes.copy()
    if "kegg_id" not in nodes.columns:
        nodes["kegg_id"] = ""
    nodes["domain_match"] = ""

    stats = {"exact": 0, "fuzzy": 0, "unmatched": 0}
    domain_id_by_name: Dict[str, str] = {}
    used_ids = set(nodes["id"])
    new_domain_nodes = []
    new_edge_rows = []

    pathway_rows = nodes[nodes["type"] == "pathway"]
    for idx, row in pathway_rows.iterrows():
        kegg_id = row["kegg_id"]
        if kegg_id and kegg_id in kegg_domains:
            domain_name, match_type = kegg_domains[kegg_id][0], "exact"
        else:
            domain_name, match_type = match_domain_by_name(row["name"], kegg_domains, fuzzy_threshold)

        if not domain_name:
            stats["unmatched"] += 1
            continue

        stats[match_type] += 1
        nodes.at[idx, "domain"] = domain_name
        nodes.at[idx, "domain_match"] = match_type

        dom_id = domain_id_by_name.get(domain_name)
        if dom_id is None:
            dom_id = _unique_id(f"D_{_slug(domain_name)}", used_ids)
            used_ids.add(dom_id)
            domain_id_by_name[domain_name] = dom_id
            new_domain_nodes.append(
                {"id": dom_id, "type": "domain", "name": domain_name, "domain": "", "kegg_id": "", "domain_match": ""}
            )
        new_edge_rows.append({"source": row["id"], "target": dom_id, "relation": "PART_OF_DOMAIN"})

    if new_domain_nodes:
        nodes = pd.concat([nodes, pd.DataFrame(new_domain_nodes)], ignore_index=True)
    if new_edge_rows:
        edges = pd.concat([edges, pd.DataFrame(new_edge_rows, columns=["source", "target", "relation"])], ignore_index=True)

    return nodes, edges, stats


def build_graph(
    model: Model,
    br08901_path: str,
    reaction_subsystem_fixes: Optional[Dict[str, str]] = None,
    subsystem_normalization: Optional[Dict[str, str]] = None,
    subsystems_to_remove: Optional[Iterable[str]] = None,
    transport_categories: Optional[Dict[str, List[str]]] = None,
    xref_db_path: Optional[str] = None,
    reaction_txt_path: Optional[str] = None,
    fuzzy_domain_threshold: float = 0.6,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Run the full pipeline (see module docstring). Returns (nodes, edges,
    kegg_pathway_nodes, kegg_pathway_edges, stats) -- the subsystem/domain graph, plus
    the independent KEGG-mapping-pathway graph from build_kegg_pathway_graph() (empty
    DataFrames if xref_db_path/reaction_txt_path aren't given). KEGG enrichment only
    runs if both are given; otherwise every subsystem pathway's domain comes straight
    from fuzzy name matching, and the KEGG-mapping graph is empty."""
    normalize_stats = normalize_subsystems(
        model, reaction_subsystem_fixes, subsystem_normalization, subsystems_to_remove
    )
    nodes, edges = build_reaction_pathway_tables(model)
    nodes, edges, unclassified = add_transport_pathways(model, nodes, edges, transport_categories)

    kegg_pw_nodes, kegg_pw_edges = _empty_nodes(), _empty_edges()
    if xref_db_path and reaction_txt_path:
        kegg_domains = load_kegg_domains(br08901_path)
        reaction_pathway_map = load_reaction_pathway_map(reaction_txt_path)
        exclude = overview_map_ids(kegg_domains)
        reaction_pathway_map = {
            kegg_id: (map_ids - exclude) for kegg_id, map_ids in reaction_pathway_map.items()
        }

        reaction_rows = nodes[nodes["type"] == "reaction"]
        kegg_reaction_id = resolve_kegg_reaction_id_sets(model, reaction_rows["id"], xref_db_path)

        nodes = enrich_with_kegg(nodes, edges, kegg_reaction_id, reaction_pathway_map)
        kegg_pw_nodes, kegg_pw_edges = build_kegg_pathway_graph(
            reaction_rows["id"],
            dict(zip(reaction_rows["id"], reaction_rows["name"])),
            kegg_reaction_id,
            reaction_pathway_map,
            kegg_domains,
        )
    else:
        nodes["kegg_id"] = ""

    nodes, edges, domain_stats = assign_domains(nodes, edges, br08901_path, fuzzy_domain_threshold)

    stats = dict(normalize_stats)
    stats.update({f"domain_{k}": v for k, v in domain_stats.items()})
    stats["transport_unclassified"] = len(unclassified)
    stats["kegg_pathways"] = int((kegg_pw_nodes["type"] == "kegg_pathway").sum()) if not kegg_pw_nodes.empty else 0
    return nodes, edges, kegg_pw_nodes, kegg_pw_edges, stats
