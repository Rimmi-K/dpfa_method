"""Tables behind the Candidate and Linking maps."""
import numpy as np
import pandas as pd

from .core import METABOLITE_PATHWAY_KEYS, pathway_reaction_sets
from .specificity import informative_reaction_ids


def select_candidate_cells(pairs, pathways):
    """Keep passing and contextual scores, preferring passing cells in merged groups."""
    graded = pairs.loc[
        pairs["candidate_metabolite"]
        & pairs["pair_class"].eq("graded")
        & ~pairs["metabolite_switch"]
        & pairs["Pathway Group"].isin(pathways)
    ]
    cells = (
        graded.assign(_magnitude=graded["SCC_adj"].abs())
        .sort_values(["passes", "_magnitude"], ascending=False)
        .drop_duplicates(METABOLITE_PATHWAY_KEYS)
        .drop(columns="_magnitude")
    )
    assert set(cells.loc[cells["passes"], "metabolite_id"]) == set(
        pairs.loc[pairs["candidate_metabolite"], "metabolite_id"]
    )
    return cells


def annotate_candidate_cells(cells, membership, drf):
    """Keep shared support visible without treating its repeated annotations as independent."""
    passing = cells.loc[cells["passes"], METABOLITE_PATHWAY_KEYS]
    reaction_sets = pathway_reaction_sets(membership)
    informative = informative_reaction_ids(drf)
    support = reaction_sets.reindex(pd.MultiIndex.from_frame(passing))
    support = support.map(lambda reactions: ";".join(sorted(reactions & informative))
                          if isinstance(reactions, frozenset) else "")
    keys = passing.assign(support=support.to_numpy())
    shared = keys.loc[keys.support.ne("") & keys.duplicated(["metabolite_id", "support"], keep=False), "support"]
    return cells.assign(
        candidate_block=np.where(cells["displayed_linking_metabolite"],
                                 "Linking", "Other candidates"),
        shared_drf_support=shared.reindex(cells.index).fillna(""),
        map_linking_evidence=cells["passes"],
    )


def save_cells(folder, pairs, membership, drf, pathways):
    candidate = annotate_candidate_cells(select_candidate_cells(pairs, pathways), membership, drf)
    linking = pairs.loc[pairs["map_role"].fillna("").ne("")]
    columns = [
        "metabolite_id", "Metabolites", "Pathway Group", "Metabolic Pathways", "SCC_adj",
        "passes", "Reactions", "candidate_metabolite", "displayed_linking_metabolite",
        "map_linking_evidence",
    ]
    linking.to_csv(folder / "linking.csv", columns=columns, index=False, float_format="%.17g")
    candidate.to_csv(folder / "candidate.csv", columns=columns + ["candidate_block", "shared_drf_support"],
                     index=False, float_format="%.17g")
