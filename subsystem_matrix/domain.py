"""
KEGG BRITE br08901 domain hierarchy (br08901.json): a fixed 3-level tree of
top-category (e.g. "Metabolism") -> domain (e.g. "Carbohydrate metabolism") ->
pathway leaf ("00010  Glycolysis / Gluconeogenesis"), used to assign a `domain`
to each pathway node in the subsystem_matrix graph.

Domain isn't restricted to the "Metabolism" branch: transport pathway nodes
(see core.add_transport_pathways) are expected to resolve under "Environmental
Information Processing" -> "Membrane transport" instead.
"""

import difflib
import json
import re
from typing import Dict, Optional, Tuple

_LEAF_RE = re.compile(r"^(\d{5})\s+(.+)$")

OVERVIEW_DOMAIN_NAME = "Global and overview maps"


def load_kegg_domains(br08901_path: str) -> Dict[str, Tuple[str, str]]:
    """{"00010": ("Carbohydrate metabolism", "Glycolysis / Gluconeogenesis"), ...}"""
    with open(br08901_path, encoding="utf-8") as f:
        tree = json.load(f)

    leaves: Dict[str, Tuple[str, str]] = {}
    for top in tree.get("children", []):
        for dom in top.get("children", []):
            domain_name = dom.get("name", "")
            for leaf in dom.get("children", []) or []:
                match = _LEAF_RE.match(leaf.get("name", ""))
                if match:
                    leaves[match.group(1)] = (domain_name, match.group(2))
    return leaves


def overview_map_ids(kegg_domains: Dict[str, Tuple[str, str]]) -> set:
    """KEGG map ids under the "Global and overview maps" domain (map01100 Metabolic
    pathways, 01110, 01120, 01200 Carbon metabolism, ...) -- these aggregate reactions
    from many unrelated pathways and aren't informative subsystem groupings, so
    pipeline.build_graph() excludes them before pathway assignment / domain voting."""
    return {mid for mid, (domain, _) in kegg_domains.items() if domain == OVERVIEW_DOMAIN_NAME}


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def match_domain_by_name(
    pathway_name: str,
    kegg_domains: Dict[str, Tuple[str, str]],
    fuzzy_threshold: float = 0.6,
) -> Tuple[Optional[str], str]:
    """Fuzzy-match pathway_name against KEGG leaf names. Returns (domain, "fuzzy") on a
    match above fuzzy_threshold, else (None, "")."""
    target = _normalize(pathway_name)
    best_domain, best_score = None, 0.0
    for domain_name, kegg_name in kegg_domains.values():
        score = difflib.SequenceMatcher(None, target, _normalize(kegg_name)).ratio()
        if score > best_score:
            best_score, best_domain = score, domain_name

    if best_domain and best_score >= fuzzy_threshold:
        return best_domain, "fuzzy"
    return None, ""
