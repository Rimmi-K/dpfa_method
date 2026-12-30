"""Compute specificity weights and weighted enrichment probabilities."""

from typing import Tuple

import numpy as np
from scipy.stats import hypergeom


def hypergeometric_specificity(a_i: int, A_i: int, S: int, M: int) -> float:
    """
    s_i = P(X >= a_i), X ~ Hypergeometric(M, S, A_i) -- entity i's one-sided
    specificity p-value to the "significant" set S out of background M.

    M -- background population size (e.g. reactions in the union of a
         tissue's control+experimental CS-GSM).
    S -- number of background items flagged significant (e.g. DRF-significant
         reactions).
    A_i -- number of items associated with entity i (e.g. reactions touching
           metabolite i).
    a_i -- number of entity i's A_i associated items that are flagged
           significant.

    Returns 1.0 (least specific -- nothing to test) if A_i <= 0. a_i is
    clamped to [0, min(A_i, S)] so an inconsistent (a_i > A_i or a_i > S)
    caller input can't push the hypergeometric survival function out of its
    valid domain.
    """
    if A_i <= 0:
        return 1.0
    a_i = max(0, min(a_i, A_i, S))
    return float(hypergeom.sf(a_i - 1, M, S, A_i))


def sigmoid_weight(p: float, a: float = 1.0, b: float = -1.0, eps: float = 1e-12) -> float:
    """
    w = 1 / (1 + exp(a * (log10(clip(p)) - b))) -- same formula/defaults as
    hypeR-GEM's `.sigmoid_transformation` (a=steepness, b=log10(p) half-point;
    default b=-1 means p=0.1 is the half-point). p is clipped to
    [eps, 1-eps] before the log10 to avoid -inf at p=0. w in (0, 1): p -> 0
    gives w -> 1 (fully specific), p -> 1 gives w -> 0.
    """
    p_clipped = min(max(p, eps), 1 - eps)
    return float(1.0 / (1.0 + np.exp(a * (np.log10(p_clipped) - b))))


def specificity_weight(
    a_i: int, A_i: int, S: int, M: int, a: float = 1.0, b: float = -1.0
) -> Tuple[float, float]:
    """(s_i, w_i) in one call -- the common case."""
    s_i = hypergeometric_specificity(a_i, A_i, S, M)
    return s_i, sigmoid_weight(s_i, a=a, b=b)


def weighted_hypergeometric_enrichment(
    background: int, geneset_size: int, weighted_overlap: float, weighted_drawn: float
) -> float:
    """
    p = P(X >= round(weighted_overlap)), X ~ Hypergeometric(background,
    geneset_size, round(weighted_drawn)) -- mirrors hypeR-GEM's
    `.weighted_hyper_enrichment` tier-2 test: the geneset/pathway's own size
    (`geneset_size`) stays an unweighted count, only the overlap ("hits") and
    drawn ("signature total") sums are weighted, both built by the caller as
    weighted sums over whatever "in geneset" / "in signature" sets apply
    (pathway's reactions / DRF reactions for Task 2.1a; real DEGs / predicted
    gene scores for Task 3).

    weighted_overlap and weighted_drawn are rounded to the nearest int here
    (hypergeom's k/q parameters are integer draw counts) -- same rounding
    hypeR-GEM's own R code applies before its `phyper` call.
    """
    k_w = round(weighted_overlap)
    n_w = round(weighted_drawn)
    return float(hypergeom.sf(k_w - 1, background, geneset_size, n_w))
