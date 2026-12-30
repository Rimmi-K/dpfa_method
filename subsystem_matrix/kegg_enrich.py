"""
Resolve KEGG reaction/pathway IDs for model reactions.

Chain: BiGG reaction id -> MetaNetX id (via xref.db, built by build_xref_db.py from
MetaNetX xref TSVs) -> KEGG reaction id (rn:R#####) -> KEGG pathway map id (via
reaction.txt, a KEGG rn->path/map TSV dump), so pathway nodes can be anchored to a
KEGG BRITE domain (see domain.py) by ID instead of by fuzzy name matching.

Standalone from 4_enrich_mnx.py: that script writes KEGG (and other) xrefs back onto
a model's annotation dict; this module only resolves IDs in memory for pipeline.py.

pipeline.build_graph uses resolve_kegg_reaction_id_sets() (2026-09-30): ALL KEGG reaction ids
of a reaction -- the model's own `kegg.reaction` annotation plus every KEGG id of every
MetaNetX id reached from the BiGG id or from the model's `metanetx.reaction` annotation. The
older single-id path (find_kegg_reaction_id / resolve_kegg_reaction_ids: first KEGG id of the
first MetaNetX hit, SQL LIMIT 1, model annotation ignored) missed KEGG ids for 170 reactions
that iJO1366 itself annotates, see results/Ecoli_Gerosa2015/DPFA/kegg_annotation_audit/REPORT.md.
EC numbers are deliberately NOT used (one EC often sits on several maps).
"""

import re
import sqlite3
from typing import Dict, Iterable, Optional, Set


def _id_variants(bigg_id: str):
    clean = re.sub(r"^[MR]_", "", bigg_id)
    clean = re.sub(r"_[a-z]$", "", clean)
    return [bigg_id, clean, bigg_id.replace("__", "_"), bigg_id.upper(), bigg_id.lower()]


def find_kegg_reaction_id(cursor: sqlite3.Cursor, bigg_id: str) -> Optional[str]:
    """BiGG reaction id -> KEGG reaction id ("R00253"), or None if unresolved."""
    for variant in _id_variants(bigg_id):
        cursor.execute(
            "SELECT DISTINCT mnx_id FROM xref "
            "WHERE LOWER(external_id) = LOWER(?) AND source = 'bigg.reaction' AND type = 'reaction' LIMIT 1",
            (variant,),
        )
        row = cursor.fetchone()
        if not row:
            continue
        cursor.execute(
            "SELECT external_id FROM xref WHERE mnx_id = ? AND source = 'kegg.reaction' AND type = 'reaction' LIMIT 1",
            (row[0],),
        )
        kegg_row = cursor.fetchone()
        if kegg_row:
            return kegg_row[0]
    return None


def resolve_kegg_reaction_ids(reaction_ids: Iterable[str], xref_db_path: str) -> Dict[str, str]:
    """BiGG reaction id -> KEGG reaction id for every id in reaction_ids that resolves
    (opens/closes its own xref.db connection). Shared by pipeline.enrich_with_kegg()
    and pipeline.build_kegg_pathway_graph() so each model reaction is only resolved
    once per build_graph() run."""
    conn = sqlite3.connect(xref_db_path)
    cursor = conn.cursor()
    try:
        resolved = {}
        for rxn_id in reaction_ids:
            kegg_id = find_kegg_reaction_id(cursor, rxn_id)
            if kegg_id:
                resolved[rxn_id] = kegg_id
        return resolved
    finally:
        conn.close()


def _as_list(value) -> list:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def resolve_kegg_reaction_id_sets(model, reaction_ids: Iterable[str], xref_db_path: str) -> Dict[str, Set[str]]:
    """
    BiGG reaction id -> set of ALL KEGG reaction ids ("R00200", ...) for every id in
    reaction_ids that resolves at all. Union of
      1. the model's own annotation["kegg.reaction"],
      2. every KEGG id of every MetaNetX id matched by the BiGG id (same id variants as
         find_kegg_reaction_id, but no LIMIT 1),
      3. every KEGG id of the model's own annotation["metanetx.reaction"] ids.
    `model` is a cobra.Model (reactions looked up by id; ids missing from it only get 2).
    """
    conn = sqlite3.connect(xref_db_path)
    cursor = conn.cursor()
    try:
        def kegg_of_mnx(mnx_id):
            cursor.execute("SELECT external_id FROM xref WHERE mnx_id = ? AND source = 'kegg.reaction' "
                           "AND type = 'reaction'", (mnx_id,))
            return {row[0] for row in cursor.fetchall()}

        resolved: Dict[str, Set[str]] = {}
        for rxn_id in reaction_ids:
            ids: Set[str] = set()
            annotation = model.reactions.get_by_id(rxn_id).annotation if rxn_id in model.reactions else {}
            ids.update(_as_list(annotation.get("kegg.reaction")))
            mnx_ids: Set[str] = set(_as_list(annotation.get("metanetx.reaction")))
            for variant in _id_variants(rxn_id):
                cursor.execute("SELECT DISTINCT mnx_id FROM xref WHERE external_id = ? COLLATE NOCASE "
                               "AND source = 'bigg.reaction' AND type = 'reaction'", (variant,))
                found = {row[0] for row in cursor.fetchall()}
                if found:
                    mnx_ids |= found
                    break
            for mnx_id in mnx_ids:
                ids |= kegg_of_mnx(mnx_id)
            if ids:
                resolved[rxn_id] = ids
        return resolved
    finally:
        conn.close()


def load_reaction_pathway_map(reaction_txt_path: str) -> Dict[str, Set[str]]:
    """KEGG reaction id -> set of KEGG pathway map ids, from "rn:R##### <TAB> path:map#####" lines."""
    mapping: Dict[str, Set[str]] = {}
    with open(reaction_txt_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            rn, path = parts
            if not rn.startswith("rn:") or not path.startswith("path:map"):
                continue
            mapping.setdefault(rn[len("rn:"):], set()).add(path[len("path:map"):])
    return mapping
