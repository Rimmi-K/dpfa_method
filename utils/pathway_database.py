import os
import logging
from typing import List, Dict, Optional, Set
import pandas as pd
import hashlib


class PathwayDatabase:
    """
    Centralized manager for working with the curated subsystem/pathway/domain graph
    produced by dpfa.subsystem_matrix (nodes.csv + edges.csv long tables, normally
    hand-curated in Cytoscape -- see subsystem_matrix/__main__.py).

    Internally rebuilds the same reaction x pathway binary matrix the old wide-CSV
    format exposed directly, so pathway-name-keyed config (pathway_merging,
    pathway_filter whitelist/blacklist, ...) and every get_*_for_pathway caller keep
    working unchanged. Adds analogous get_*_for_domain methods on top of the graph's
    PART_OF_DOMAIN edges.

    Attributes:
        graph_dir (str): directory this graph was loaded from -- e.g. rdpfa.quality_metrics
            looks for a sibling kegg_pathways/ subfolder (dpfa.subsystem_matrix's separate
            KEGG-mapping pathway graph) under this same path.
        nodes (pd.DataFrame): raw nodes table (id, type, name, domain, ...)
        edges (pd.DataFrame): raw edges table (source, target, relation)
        matrix (pd.DataFrame): reaction x pathway membership matrix (by pathway name)
        pathway_to_domain (Dict[str, str]): pathway name -> domain name
        all_pathways (List[str]): List of all pathways in the database
        all_reactions (List[str]): List of all reactions in the database
        all_domains (List[str]): List of all domains in the database
    """

    def __init__(self, graph_dir: str):
        nodes_path = os.path.join(graph_dir, "nodes.csv")
        edges_path = os.path.join(graph_dir, "edges.csv")
        if not os.path.exists(nodes_path) or not os.path.exists(edges_path):
            raise FileNotFoundError(
                f"Pathway graph not found: expected {nodes_path} and {edges_path} "
                f"(run `python -m dpfa.subsystem_matrix <config.yaml>` first)"
            )

        logging.info(f"Loading pathway graph from {graph_dir}")

        self.graph_dir = graph_dir
        self.nodes = pd.read_csv(nodes_path, dtype=str).fillna("")
        self.edges = pd.read_csv(edges_path, dtype=str).fillna("")

        reaction_ids = set(self.nodes.loc[self.nodes["type"] == "reaction", "id"])
        pathway_name_by_id = dict(
            zip(
                self.nodes.loc[self.nodes["type"] == "pathway", "id"],
                self.nodes.loc[self.nodes["type"] == "pathway", "name"],
            )
        )
        domain_name_by_id = dict(
            zip(
                self.nodes.loc[self.nodes["type"] == "domain", "id"],
                self.nodes.loc[self.nodes["type"] == "domain", "name"],
            )
        )

        self.all_reactions = sorted(reaction_ids)
        self.all_pathways = sorted(set(pathway_name_by_id.values()))

        if not self.all_reactions or not self.all_pathways:
            raise ValueError(f"Pathway graph is empty: {graph_dir}")

        part_of = self.edges[
            (self.edges["relation"] == "PART_OF")
            & self.edges["source"].isin(reaction_ids)
            & self.edges["target"].isin(pathway_name_by_id)
        ].copy()
        part_of["pathway_name"] = part_of["target"].map(pathway_name_by_id)

        if part_of.empty:
            self.matrix = pd.DataFrame(0, index=self.all_reactions, columns=self.all_pathways)
        else:
            self.matrix = (
                part_of.assign(value=1)
                .pivot_table(
                    index="source", columns="pathway_name", values="value", aggfunc="max", fill_value=0
                )
                .reindex(index=self.all_reactions, columns=self.all_pathways, fill_value=0)
                .astype(int)
            )

        part_of_domain = self.edges[
            (self.edges["relation"] == "PART_OF_DOMAIN")
            & self.edges["source"].isin(pathway_name_by_id)
            & self.edges["target"].isin(domain_name_by_id)
        ]
        self.pathway_to_domain: Dict[str, str] = dict(
            zip(
                part_of_domain["source"].map(pathway_name_by_id),
                part_of_domain["target"].map(domain_name_by_id),
            )
        )
        self.all_domains = sorted(set(self.pathway_to_domain.values()))

        logging.info(
            f"Loaded pathway graph: {len(self.all_reactions)} reactions, "
            f"{len(self.all_pathways)} pathways, {len(self.all_domains)} domains"
        )

        reactions_with_pathways = (self.matrix.sum(axis=1) > 0).sum()
        avg_pathways_per_reaction = self.matrix.sum(axis=1).mean()

        logging.info(
            f"Coverage: {reactions_with_pathways}/{len(self.all_reactions)} reactions have pathways "
            f"(avg {avg_pathways_per_reaction:.2f} pathways/reaction)"
        )

    def get_pathways_for_reaction(self, rxn_id: str) -> List[str]:
        """
        Return list of metabolic pathways for a reaction.

        """
        if rxn_id not in self.matrix.index:
            return []

        pathway_mask = self.matrix.loc[rxn_id] == 1
        return self.matrix.columns[pathway_mask].tolist()

    def get_reactions_for_pathway(self, pathway: str) -> List[str]:
        """
        Return list of reactions in a metabolic pathway.

        """
        if pathway not in self.matrix.columns:
            pathway_lower = pathway.lower()
            for col in self.matrix.columns:
                if col.lower() == pathway_lower:
                    pathway = col
                    break
            else:
                return []

        rxn_mask = self.matrix[pathway] == 1
        return self.matrix.index[rxn_mask].tolist()

    def get_reactions_for_pathway_group(
        self,
        pathway_group: str,
        pathway_merging: Optional[Dict[str, List[str]]] = None,
    ) -> List[str]:
        """
        Union of reactions across all raw subsystems that map to `pathway_group`
        under pathway_merging (new_name -> [old_names]). Falls back to treating
        pathway_group as a raw subsystem name if it isn't a merging key (or no
        merging dict is given).
        """
        raw_names = list((pathway_merging or {}).get(pathway_group, [])) or [pathway_group]

        reactions: Set[str] = set()
        for name in raw_names:
            reactions.update(self.get_reactions_for_pathway(name))

        return sorted(reactions)

    def get_all_pathways(self, exclude_empty: bool = False) -> List[str]:
        """
        Return list of all metabolic pathways in the database.

        """
        if not exclude_empty:
            return self.all_pathways.copy()

        return [pw for pw in self.all_pathways if self.matrix[pw].sum() > 0]

    def get_all_reactions(self, with_pathways_only: bool = False) -> List[str]:
        """
        Return list of all reactions in the database.

        """
        if not with_pathways_only:
            return self.all_reactions.copy()

        return [rxn for rxn in self.all_reactions if self.matrix.loc[rxn].sum() > 0]

    def map_to_unified(self, kegg_pathway: str, unified_mapping: Optional[Dict[str, str]] = None) -> str:
        """Keep the original pathway name when no mapping is supplied."""
        return (unified_mapping or {}).get(kegg_pathway, kegg_pathway)

    def assign_global_colors(
        self, pathways: Optional[List[str]] = None, palette: str = "tab20"
    ) -> Dict[str, str]:
        """
        Assign unique colors to metabolic pathways.

        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors
        except ImportError:
            logging.warning("matplotlib not available, using fallback colors")
            return self._assign_colors_fallback(pathways)

        if pathways is None:
            pathways = self.get_all_pathways(exclude_empty=True)

        try:
            cmap = plt.get_cmap(palette)
            if palette.startswith("tab"):
                base_colors = [mcolors.rgb2hex(cmap(i)) for i in range(cmap.N)]
            elif palette.startswith("Set"):
                base_colors = [mcolors.rgb2hex(cmap(i)) for i in range(cmap.N)]
            else:
                n_colors = min(len(pathways), 50)
                base_colors = [mcolors.rgb2hex(cmap(i / n_colors)) for i in range(n_colors)]
        except Exception as e:
            logging.warning(f"Palette {palette} not available, using default: {e}")
            base_colors = list(mcolors.TABLEAU_COLORS.values())

        while len(base_colors) < len(pathways):
            base_colors.extend(base_colors)

        colors = {}
        used_colors = set()

        for pathway in sorted(pathways):
            hash_val = int(hashlib.md5(pathway.encode()).hexdigest(), 16)
            color_idx = hash_val % len(base_colors)
            color = base_colors[color_idx]

            attempt = 0
            while color in used_colors and attempt < len(base_colors):
                color_idx = (color_idx + 1) % len(base_colors)
                color = base_colors[color_idx]
                attempt += 1

            if color in used_colors:
                import random

                random.seed(hash_val)
                color = f"#{random.randint(0, 0xFFFFFF):06x}"

            colors[pathway] = color
            used_colors.add(color)

        logging.info(f"Assigned {len(colors)} unique colors to pathways")

        return colors

    def _assign_colors_fallback(self, pathways: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Fallback method for assigning colors without matplotlib.
        Uses basic CSS/HTML color palette.
        """
        if pathways is None:
            pathways = self.get_all_pathways(exclude_empty=True)

        base_colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
            "#aec7e8",
            "#ffbb78",
            "#98df8a",
            "#ff9896",
            "#c5b0d5",
            "#c49c94",
            "#f7b6d2",
            "#c7c7c7",
            "#dbdb8d",
            "#9edae5",
            "#393b79",
            "#637939",
            "#8c6d31",
            "#843c39",
            "#7b4173",
            "#5254a3",
            "#8ca252",
            "#bd9e39",
            "#ad494a",
            "#a55194",
        ]

        colors = {}
        used_colors = set()

        for pathway in sorted(pathways):
            hash_val = int(hashlib.md5(pathway.encode()).hexdigest(), 16)
            color_idx = hash_val % len(base_colors)
            color = base_colors[color_idx]

            attempt = 0
            while color in used_colors and attempt < len(base_colors):
                color_idx = (color_idx + 1) % len(base_colors)
                color = base_colors[color_idx]
                attempt += 1

            if color in used_colors:
                import random

                random.seed(hash_val)
                color = f"#{random.randint(0, 0xFFFFFF):06x}"

            colors[pathway] = color
            used_colors.add(color)

        return colors

    def get_domain_for_pathway(self, pathway: str) -> Optional[str]:
        """
        Return the domain a pathway belongs to, or None if it has none assigned yet
        (still needs manual curation in Cytoscape) or the pathway doesn't exist.
        """
        if pathway in self.pathway_to_domain:
            return self.pathway_to_domain[pathway]

        pathway_lower = pathway.lower()
        for name, domain in self.pathway_to_domain.items():
            if name.lower() == pathway_lower:
                return domain
        return None

    def get_pathways_for_domain(self, domain: str) -> List[str]:
        """
        Return list of pathways assigned to a domain.
        """
        return sorted(pw for pw, dom in self.pathway_to_domain.items() if dom == domain)

    def get_reactions_for_domain(self, domain: str) -> List[str]:
        """
        Return list of reactions in any pathway assigned to a domain.
        """
        reactions: Set[str] = set()
        for pathway in self.get_pathways_for_domain(domain):
            reactions.update(self.get_reactions_for_pathway(pathway))
        return sorted(reactions)

    def get_all_domains(self, exclude_empty: bool = False) -> List[str]:
        """
        Return list of all domains in the database.
        """
        if not exclude_empty:
            return self.all_domains.copy()

        return [dom for dom in self.all_domains if self.get_reactions_for_domain(dom)]

    def get_coverage_stats(self) -> Dict[str, any]:
        """
        Return database coverage statistics.

        Returns:
            Dictionary with statistics:
            - total_reactions: Total reactions
            - reactions_with_pathways: Reactions with pathways
            - total_pathways: Total pathways
            - pathways_with_reactions: Pathways with reactions
            - avg_pathways_per_reaction: Average pathways per reaction
            - avg_reactions_per_pathway: Average reactions per pathway
            - max_pathways_per_reaction: Maximum pathways for one reaction
            - max_reactions_per_pathway: Maximum reactions in one pathway
        """
        rxn_counts = self.matrix.sum(axis=1)
        pw_counts = self.matrix.sum(axis=0)

        return {
            "total_reactions": len(self.all_reactions),
            "reactions_with_pathways": (rxn_counts > 0).sum(),
            "total_pathways": len(self.all_pathways),
            "pathways_with_reactions": (pw_counts > 0).sum(),
            "avg_pathways_per_reaction": rxn_counts.mean(),
            "avg_reactions_per_pathway": pw_counts.mean(),
            "max_pathways_per_reaction": rxn_counts.max(),
            "max_reactions_per_pathway": pw_counts.max(),
        }

    def find_multi_pathway_reactions(self, min_pathways: int = 3) -> List[tuple]:
        """
        Find reactions belonging to multiple pathways.
        """
        results = []

        for rxn_id in self.all_reactions:
            pathways = self.get_pathways_for_reaction(rxn_id)
            if len(pathways) >= min_pathways:
                results.append((rxn_id, len(pathways), pathways))

        results.sort(key=lambda x: x[1], reverse=True)

        return results


def load_pathway_database(graph_dir: str = "data/models/subsystem_graph") -> PathwayDatabase:
    """
    Convenience function to load pathway database.
    """
    return PathwayDatabase(graph_dir)
