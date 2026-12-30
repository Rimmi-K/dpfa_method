"""Compute stoichiometric metabolite turnover by pathway and compare paired states."""

from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np

from .flux_utils import FLUX_METHOD_DEFAULT, solve_fluxes

# Direct callers can override the default through the analysis configuration.
DEFAULT_MIN_FLUX = 1e-5
DEFAULT_SENTINEL = 6.0


def compute_metabolite_turnover(
    model,
    reaction_to_pathways: Callable[[str], Optional[List[str]]],
    excluded_pathways: Optional[Iterable[str]] = None,
    return_rxns: bool = False,
    store_contribs: bool = True,
    flux_method: str = FLUX_METHOD_DEFAULT,
) -> Union[
    Dict[Tuple[str, str], float],
    Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], List[Tuple[str, float]]]],
]:
    """Sum absolute stoichiometric fluxes and optionally retain reaction contributions."""
    fluxes = solve_fluxes(model, flux_method)

    flux_sum: Dict[Tuple[str, str], float] = defaultdict(float)
    rxn_details: Dict[Tuple[str, str], List[Tuple[str, float]]] = defaultdict(list)

    excluded_set = set(excluded_pathways) if excluded_pathways else None

    for met in model.metabolites:
        for rxn in met.reactions:
            pathways = reaction_to_pathways(rxn.id)
            if not pathways:
                continue

            contrib = abs(float(fluxes.get(rxn.id, 0.0)))
            if contrib == 0.0:
                continue

            for pathway in pathways:
                if excluded_set and pathway in excluded_set:
                    continue

                key = (met.id, pathway)
                flux_sum[key] += contrib

                if return_rxns:
                    if store_contribs:
                        rxn_details[key].append((rxn.id, contrib))
                    else:
                        rxn_details[key].append((rxn.id, 1.0))

    if return_rxns:
        return dict(flux_sum), dict(rxn_details)
    return dict(flux_sum)


def compute_metabolite_turnover_by_subsystem(
    model,
    pathway_db,
    excluded_subsystems: Optional[Iterable[str]] = None,
    return_rxns: bool = False,
    store_contribs: bool = True,
    flux_method: str = FLUX_METHOD_DEFAULT,
):
    """Group turnover by subsystem membership."""
    return compute_metabolite_turnover(
        model,
        pathway_db.get_pathways_for_reaction,
        excluded_subsystems,
        return_rxns,
        store_contribs,
        flux_method,
    )


def compute_metabolite_turnover_by_kegg_pathway(
    model,
    kegg_pathway_reactions: Dict[str, Set[str]],
    flux_method: str = FLUX_METHOD_DEFAULT,
) -> Dict[Tuple[str, str], float]:
    """Group turnover by KEGG pathway membership."""
    reaction_to_pathways: Dict[str, List[str]] = defaultdict(list)
    for pathway, rxn_ids in kegg_pathway_reactions.items():
        for rxn_id in rxn_ids:
            reaction_to_pathways[rxn_id].append(pathway)
    return compute_metabolite_turnover(model, reaction_to_pathways.get, flux_method=flux_method)


DEFAULT_SCC_EFFECT = 0.2  # |SCC_adj| >= 0.2 <=> a 1.5x change relative to the growth background


def continuous_turnover(
    rxn_details: Dict[Tuple[str, str], List[Tuple[str, float]]],
    model=None,
    exclude_reactions: Optional[Iterable[str]] = None,
    use_stoichiometry: bool = True,
) -> Dict[Tuple[str, str], float]:
    """
    T_{m,P} = sum_r |v_r * s_{m,r}| over the pair's reactions that are NOT in
    `exclude_reactions`. mc-DPFA uses the full sum, including On/Off reactions;
    callers may still supply exclusions for sensitivity analyses.

    rxn_details is compute_metabolite_turnover(..., return_rxns=True, store_contribs=True)'s
    per-pair [(reaction_id, |v_r|), ...]; no second flux solve is needed. With
    use_stoichiometry the |v_r| is multiplied by |s_{m,r}| read off `model`.
    """
    excluded = set(exclude_reactions) if exclude_reactions else set()
    coef: Dict[Tuple[str, str], float] = {}
    if use_stoichiometry and model is not None:
        for rxn in model.reactions:
            for met, s in rxn.metabolites.items():
                coef[(rxn.id, met.id)] = abs(float(s))
    out: Dict[Tuple[str, str], float] = {}
    for (met_id, pathway), contribs in rxn_details.items():
        total = 0.0
        for rxn_id, contrib in contribs:
            if rxn_id in excluded:
                continue
            total += contrib * coef.get((rxn_id, met_id), 1.0)
        if total > 0.0:
            out[(met_id, pathway)] = total
    return out


def metabolite_turnover_switches(turnover_experimental: Dict, turnover_control: Dict) -> Set[str]:
    """IDs whose total turnover over all supplied pathways switches on or off.

    Turnovers are nonnegative stoichiometric sums. Exact zero is intentional:
    min_flux remains the separate pair-level signal floor. Supply all annotated
    pathways, before ranking/display exclusions, so a local pathway switch does
    not remove a metabolite active elsewhere in both conditions.
    """
    totals = []
    for turnover in (turnover_experimental, turnover_control):
        summed = defaultdict(float)
        for (mid, _pathway), value in turnover.items():
            summed[mid] += value
        totals.append(summed)
    exp, ctrl = totals
    return {mid for mid in set(exp) | set(ctrl) if (exp[mid] == 0.0) != (ctrl[mid] == 0.0)}


def scc_adj_from_turnover(
    turnover_experimental: Dict,
    turnover_control: Dict,
    min_flux: float = DEFAULT_MIN_FLUX,
    effect: float = DEFAULT_SCC_EFFECT,
) -> Tuple[Dict, float]:
    """
    Growth-centred symmetric change of turnover per (metabolite, pathway) pair:

        r~      = median(T_A / T_B) over the pairs with non-zero turnover on both sides
        SCC_adj = (T_A - r~ T_B) / (T_A + r~ T_B)        A = experimental, B = control

    Centring in ratio space: a pair that only follows the global scale (growth rate) gets
    SCC_adj = 0 in every comparison. r~ is mc-DPFA's own background, a median over
    (metabolite, pathway) pairs; the DRF background C~ (utils.flux_utils, a median over reactions)
    gives the same ratio (1 + C~)/(1 - C~) when the comparison is dominated by growth scaling
    (Gerosa, Ishii dilution rates), but not in general: in the Ishii knock-outs r~ = 1.0 while
    C~ ranges from -0.03 to +0.21 (results/ctilde_check).
    A pair is kept if max(T_A, T_B) >= min_flux. Pair classes:
        "graded"           both sides >= min_flux, or sub-floor with |SCC_adj| < effect
        "subfloor_effect"  0 < min(T) < min_flux and |SCC_adj| >= effect after the floor
                           T_A' = max(T_A, f), T_B' = max(r~ T_B, f) -- the apparent effect
                           is created by the cut itself, so the pair is not interpreted
        "one_sided"        one side exactly 0; never a candidate under the graded gate
    Only "graded" pairs are meant to be interpreted.

    Returns ({key: {"T_exp", "T_ctrl", "scc_adj", "pair_class"}}, r~); r~ is 1.0 if no pair
    has turnover on both sides.
    """
    keys = [
        k
        for k in set(turnover_experimental) | set(turnover_control)
        if max(float(turnover_experimental.get(k, 0.0)), float(turnover_control.get(k, 0.0))) >= min_flux
    ]
    ratios = [
        float(turnover_experimental[k]) / float(turnover_control[k])
        for k in keys
        if float(turnover_experimental.get(k, 0.0)) > 0.0 and float(turnover_control.get(k, 0.0)) > 0.0
    ]
    r_tilde = float(np.median(ratios)) if ratios else 1.0
    result = {}
    for key in keys:
        ta, tb = float(turnover_experimental.get(key, 0.0)), float(turnover_control.get(key, 0.0))
        low = min(ta, tb)
        if low == 0.0:
            scc, cls = (1.0 if ta > 0.0 else -1.0), "one_sided"
        elif low < min_flux:
            a, b = max(ta, min_flux), max(r_tilde * tb, min_flux)
            scc = (a - b) / (a + b)
            cls = "subfloor_effect" if abs(scc) >= effect else "graded"
        else:
            scc, cls = (ta - r_tilde * tb) / (ta + r_tilde * tb), "graded"
        result[key] = {"T_exp": ta, "T_ctrl": tb, "scc_adj": float(scc), "pair_class": cls}
    return result, r_tilde


def log2fc_from_turnover(
    flux_experimental: Dict,
    flux_control: Dict,
    min_flux: float = DEFAULT_MIN_FLUX,
    sentinel: float = DEFAULT_SENTINEL,
) -> Dict:
    """
    log2(experimental/control) per key present in either dict -- mc-DPFA's
    canonical zero-signal convention: a key with BOTH sides below min_flux is
    dropped entirely (no signal at all, not "unchanged"); a key with exactly
    ONE side below min_flux gets +-sentinel (one-sided appearance/
    disappearance, not a literal ratio); otherwise a real log2 ratio.
    """
    result = {}
    for key in set(flux_experimental) | set(flux_control):
        exp = float(flux_experimental.get(key, 0.0))
        ctrl = float(flux_control.get(key, 0.0))
        if exp < min_flux and ctrl < min_flux:
            continue
        if exp < min_flux or ctrl < min_flux:
            result[key] = sentinel if ctrl < exp else -sentinel
        else:
            result[key] = float(np.log2(exp / ctrl))
    return result
