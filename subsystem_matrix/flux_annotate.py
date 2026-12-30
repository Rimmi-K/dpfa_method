"""
Optional reaction-node flux annotation: solves FBA on a GSM (or reads a precomputed
reaction_id/flux CSV -- e.g. one written by utils.flux_utils.process_models for a
specific control/experimental model) and adds the result as a `flux` column on
reaction node rows, so activity can be inspected while curating the graph in
Cytoscape (e.g. to spot reactions that carry zero flux in the target model).

Not part of pipeline.build_graph(): flux is a property of a *solved* model, not of
the reaction/pathway/domain structure itself, and reasonable choices of "the target
model" vary (the base model the graph was built from, or one specific tissue's
control/experimental context-specific model) -- so __main__.py wires this in as a
separate, optional step controlled by subsystem_matrix_build.include_flux / flux_csv.
"""

import pandas as pd
from cobra import Model

from ..utils.flux_utils import solve_fluxes


def flux_from_model(model: Model) -> pd.Series:
    """Solve the model with utils.flux_utils.solve_fluxes (pFBA by default, as
    process_models) and return reaction id -> flux, with |flux| < 1e-5 zeroed out
    (matches utils.flux_utils.process_models's noise floor)."""
    fluxes = solve_fluxes(model)
    return fluxes.where(fluxes.abs() >= 1e-5, 0)


def flux_from_csv(flux_csv_path: str) -> pd.Series:
    """Read a reaction_id,flux CSV (the format utils.flux_utils.process_models writes)."""
    df = pd.read_csv(flux_csv_path)
    return df.set_index("reaction_id")["flux"]


def add_flux_column(nodes: pd.DataFrame, flux: pd.Series, column: str = "flux") -> pd.DataFrame:
    """
    Add `column` to reaction node rows from a reaction id -> flux Series. Non-reaction
    rows and reactions missing from `flux` are left "" (blank, not 0, so a genuinely
    zero flux stays visually distinct from "no data" in Cytoscape).
    """
    nodes = nodes.copy()
    is_reaction = nodes["type"] == "reaction"
    resolved = nodes.loc[is_reaction, "id"].map(flux)
    nodes[column] = ""
    nodes.loc[is_reaction, column] = resolved.where(resolved.notna(), "")
    return nodes
