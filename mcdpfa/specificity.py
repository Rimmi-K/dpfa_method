"""
mcdpfa.specificity -- continuous, condition-specific metabolite weighting for
mc-DPFA (Task 1 of the hypeR-GEM port). Replaces a binary "currency
metabolite" name-list filter with a per-tissue-comparison hypergeometric
specificity test built on utils.specificity's shared math, so a metabolite's
weight reflects how specifically it's associated with THIS comparison's own
DRF-significant reactions, instead of a fixed name list tuned for one model.

Note: no such static filter previously existed in mc-DPFA at all -- the
static list (utils.metabolites.DEFAULT_CURRENCY_METABOLITES),
excluding currency metabolites from the cross-pathway dependency graph's
candidate edges. It is untouched by this module; compute_legacy_metabolite_weights
below only reuses it as an optional comparison/debug mode for mc-DPFA, not a
restoration of prior mc-DPFA behavior.

M/S/A_i/a_i (see utils.specificity.hypergeometric_specificity):
  M   -- |reactions(model_control) U reactions(model_experimental)| (the
         tissue's full CS-GSM reaction union, active or not).
  S   -- count of DRF-significant reactions in the tissue's drf_df
         (utils.flux_utils.is_drf_significant -- the single source of truth
         for "differentially regulated", never recomputed here).
  A_i -- reactions touching metabolite i (raw met.id, NOT the
         base/compartment-merged id utils.metabolites.base_metabolite_id uses --
         this matches the granularity compute_metabolite_turnover_by_subsystem
         already keys on, (met.id, pathway), so the weight and the value it
         multiplies stay on the same footing), unioned across both models.
  a_i -- of metabolite i's A_i reactions, how many are DRF-significant.

w_i is applied as a continuous multiplier on log2fc_from_turnover()'s OUTPUT
(the log2FC_fluxsum value), not its input flux sums -- multiplying both
flux_experimental and flux_control by the same w_i before the ratio would
cancel out identically (log2(w*exp / w*ctrl) == log2(exp/ctrl)), a no-op that
would make the whole mechanism inert. Sentinel rows (+-DEFAULT_SENTINEL, one-
sided appearance/disappearance) are excluded from the multiplication and
passed through unchanged -- the sentinel is a categorical "no signal on one
side" flag baked into a fixed placeholder, not a graded ratio a specificity
weight should rescale, the same distinction utils.flux_utils already draws
for On/Off/Reversed vs. the continuous Canberra classification (structural
calls independent of any magnitude comparison).
"""

from typing import Dict, Optional, Set, Tuple

import pandas as pd

from ..utils.flux_utils import is_drf_informative, is_drf_significant
from ..utils.specificity import specificity_weight
from ..utils.turnover import DEFAULT_SENTINEL

WEIGHTING_MODES = ("specificity", "legacy", "none")


def build_background_reaction_set(model_control, model_experimental) -> Set[str]:
    """M-scope background: union of reaction ids across both CS-GSM models."""
    reactions: Set[str] = set()
    for model in (model_control, model_experimental):
        if model is None:
            continue
        reactions.update(rxn.id for rxn in model.reactions)
    return reactions


def _metabolite_reaction_sets(model_control, model_experimental) -> Dict[str, Set[str]]:
    """met.id -> set of reaction ids touching it, unioned across both models."""
    sets: Dict[str, Set[str]] = {}
    for model in (model_control, model_experimental):
        if model is None:
            continue
        for met in model.metabolites:
            sets.setdefault(met.id, set()).update(rxn.id for rxn in met.reactions)
    return sets


def compute_metabolite_specificity_weights(
    model_control,
    model_experimental,
    drf_df: pd.DataFrame,
    a: float = 1.0,
    b: float = -1.0,
) -> Dict[str, float]:
    """w_i per metabolite id (raw met.id) -- see module docstring for M/S/A_i/a_i."""
    background = build_background_reaction_set(model_control, model_experimental)
    M = len(background)

    drf_significant_reactions = set(
        drf_df.loc[drf_df["DRF_category"].apply(is_drf_significant), "reaction_id"]
    )
    S = len(drf_significant_reactions)

    reaction_sets = _metabolite_reaction_sets(model_control, model_experimental)

    weights: Dict[str, float] = {}
    for met_id, rxn_ids in reaction_sets.items():
        A_i = len(rxn_ids)
        a_i = len(rxn_ids & drf_significant_reactions)
        _, w_i = specificity_weight(a_i, A_i, S, M, a=a, b=b)
        weights[met_id] = w_i
    return weights


def informative_reaction_ids(drf_df: pd.DataFrame) -> set[str]:
    return set(drf_df.loc[drf_df["DRF_category"].apply(is_drf_informative), "reaction_id"])


def compute_pair_drf_fractions(
    model_control,
    model_experimental,
    drf_df: pd.DataFrame,
    reaction_to_pathways,
    excluded_pathways=None,
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """
    Per (metabolite id, pathway) pair, how much of the metabolite is engaged by the
    pathway's INFORMATIVE DRF reactions (utils.flux_utils.is_drf_informative: Reversed,
    Counter, Major, Minor -- On/Off, Expected and Unchanged do not count):

        a_mP   informative DRF reactions of metabolite m in pathway P
        A_mP   all reactions of m in P
        A_m    all reactions of m in the two CS-GSMs (its degree)
        f_glob = a_mP / A_m        f_in = a_mP / A_mP

    f_glob is mc-DPFA's presumption filter against currency metabolites (ATP, H2O, H+, ...):
    they have many reactions of which a pathway's DRF are a small share. On Gerosa + Ishii it
    separates the currency list as well as the plain degree does (AUC 0.86 vs 0.85) and loses
    no strong non-currency pair, unlike the hypergeometric weight w (0.77);
    results/Ishii/DPFA/mcdpfa_scc_validation/wscc_rules5/. f_in does not separate them (0.53).
    """
    informative = informative_reaction_ids(drf_df)
    excluded = set(excluded_pathways) if excluded_pathways else set()
    reaction_sets = _metabolite_reaction_sets(model_control, model_experimental)
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for met_id, rxn_ids in reaction_sets.items():
        A_m = len(rxn_ids)
        per_pathway: Dict[str, Set[str]] = {}
        for rxn_id in rxn_ids:
            for pathway in reaction_to_pathways(rxn_id) or []:
                if pathway not in excluded:
                    per_pathway.setdefault(pathway, set()).add(rxn_id)
        for pathway, rxns in per_pathway.items():
            a_mP = len(rxns & informative)
            out[(met_id, pathway)] = {
                "a_mP": a_mP, "A_mP": len(rxns), "A_m": A_m,
                "f_glob": a_mP / A_m if A_m else 0.0,
                "f_in": a_mP / len(rxns) if rxns else 0.0,
            }
    return out


def compute_legacy_metabolite_weights(model_control, model_experimental) -> Dict[str, float]:
    """
    Binary weights (0.0/1.0) from the static utils.metabolites.DEFAULT_CURRENCY_METABOLITES
    name list -- 0.0 if met.id's base id (compartment stripped, via
    utils.metabolites.base_metabolite_id) is a currency metabolite, else 1.0.
    """
    from ..utils.metabolites import DEFAULT_CURRENCY_METABOLITES, base_metabolite_id as _base_metabolite_id

    weights: Dict[str, float] = {}
    for model in (model_control, model_experimental):
        if model is None:
            continue
        for met in model.metabolites:
            base_id = _base_metabolite_id(met).lower()
            weights[met.id] = 0.0 if base_id in DEFAULT_CURRENCY_METABOLITES else 1.0
    return weights


def get_metabolite_weights(
    mode: str,
    model_control,
    model_experimental,
    drf_df: Optional[pd.DataFrame] = None,
    a: float = 1.0,
    b: float = -1.0,
) -> Optional[Dict[str, float]]:
    """
    Dispatch mc-DPFA's metabolite_weighting mode to a met_id -> weight dict:
      "specificity" (default) -- compute_metabolite_specificity_weights (requires drf_df)
      "legacy"                -- compute_legacy_metabolite_weights (static name list)
      "none"                  -- None (caller skips weighting entirely)
    """
    if mode == "none":
        return None
    if mode == "legacy":
        return compute_legacy_metabolite_weights(model_control, model_experimental)
    if mode == "specificity":
        if drf_df is None:
            raise ValueError("metabolite_weighting='specificity' requires drf_df")
        return compute_metabolite_specificity_weights(model_control, model_experimental, drf_df, a=a, b=b)
    raise ValueError(f"unknown metabolite_weighting mode: {mode!r} (expected one of {WEIGHTING_MODES})")


def apply_metabolite_weights(
    log2fc_map: Dict[Tuple[str, str], float],
    weights: Dict[str, float],
    sentinel: float = DEFAULT_SENTINEL,
) -> Dict[Tuple[str, str], float]:
    """
    Multiply each log2fc_map[(met_id, pathway)] by weights.get(met_id, 1.0),
    EXCEPT sentinel rows (abs(value) == sentinel -- log2fc_from_turnover's
    fixed placeholder for one-sided appearance/disappearance), which are
    passed through unchanged. See module docstring for why.
    """
    out: Dict[Tuple[str, str], float] = {}
    for key, value in log2fc_map.items():
        met_id, _pathway = key
        if abs(value) == sentinel:
            out[key] = value
        else:
            out[key] = value * weights.get(met_id, 1.0)
    return out
