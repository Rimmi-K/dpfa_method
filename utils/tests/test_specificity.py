"""
Unit tests for utils.specificity -- the shared hypergeometric specificity
test + sigmoid weighting (Task 1's per-metabolite weight, Task 2.1a's
per-reaction weight aggregation, Task 3's per-gene weight all build on this),
and the weighted hypergeometric ORA test it feeds (Task 2.1a's pathway
enrichment, Task 3's predicted-signature-vs-DEG enrichment).
"""

import math

import pytest
from scipy.stats import hypergeom

from dpfa.utils.specificity import (
    hypergeometric_specificity,
    sigmoid_weight,
    specificity_weight,
    weighted_hypergeometric_enrichment,
)


def test_hypergeometric_specificity_matches_scipy_directly():
    # M=20 background items, S=8 flagged significant, entity i touches A_i=5
    # items, a_i=4 of them significant -- s_i = P(X>=4), X~Hypergeom(20,8,5).
    expected = float(hypergeom.sf(4 - 1, 20, 8, 5))
    assert hypergeometric_specificity(a_i=4, A_i=5, S=8, M=20) == pytest.approx(expected)


def test_hypergeometric_specificity_hand_computed_small_case():
    # M=10, S=5 (half the background significant), entity touches A_i=2,
    # a_i=2 (both of the entity's items are significant) -- this should be a
    # small p-value (high specificity): P(X>=2), X~Hypergeom(10,5,2).
    # P(X=2) = C(5,2)*C(5,0)/C(10,2) = 10*1/45 = 10/45; P(X>=2) = P(X=2) since
    # max draw is 2.
    expected = 10.0 / 45.0
    assert hypergeometric_specificity(a_i=2, A_i=2, S=5, M=10) == pytest.approx(expected)


def test_hypergeometric_specificity_a_i_zero_when_no_associated_items():
    assert hypergeometric_specificity(a_i=0, A_i=0, S=5, M=20) == 1.0


def test_hypergeometric_specificity_clamps_inconsistent_a_i():
    # a_i can't exceed A_i or S -- clamped rather than raising, since callers
    # composing this from independently-computed counts (e.g. floating
    # aggregation upstream) shouldn't crash the whole pipeline over a
    # one-off inconsistency.
    clamped_to_A_i = hypergeometric_specificity(a_i=999, A_i=3, S=10, M=20)
    direct = hypergeometric_specificity(a_i=3, A_i=3, S=10, M=20)
    assert clamped_to_A_i == pytest.approx(direct)


def test_hypergeometric_specificity_more_specific_gives_smaller_p():
    # Same A_i, more of it overlapping the significant set -> smaller
    # (more significant) s_i.
    p_low_overlap = hypergeometric_specificity(a_i=1, A_i=5, S=10, M=30)
    p_high_overlap = hypergeometric_specificity(a_i=4, A_i=5, S=10, M=30)
    assert p_high_overlap < p_low_overlap


def test_sigmoid_weight_boundary_behavior():
    # p -> 0 gives w -> 1 (fully specific). With the default steepness a=1
    # and half-point b=-1, the eps=1e-12 clip floor (log10(p)=-12) is only
    # ~11 units past the half-point, so w approaches but doesn't reach 1.0
    # within float precision -- 1e-4 is a generous margin around the true
    # asymptote, not a tight numerical check.
    assert sigmoid_weight(1e-12) == pytest.approx(1.0, abs=1e-4)
    # NOTE: w does NOT approach 0 as p -> 1 with these defaults -- log10(p)
    # only ranges up to 0 (at p=1) for any valid probability, i.e. only ~1
    # unit past the b=-1 half-point on the *low*-weight side, so w(1) lands
    # at 1/(1+e^1) =~ 0.269, not near 0. The "most non-specific weight is
    # near-zero" intuition only holds relative to w(eps)=~1, not in absolute
    # terms -- see test_sigmoid_weight_is_monotonically_decreasing_in_p for
    # the property that actually holds everywhere in (0, 1).
    assert sigmoid_weight(1 - 1e-12) == pytest.approx(1.0 / (1.0 + math.e), rel=1e-3)


def test_sigmoid_weight_half_point_matches_default_b():
    # default b=-1 means p=0.1 (log10(p)=-1=b) is exactly the half-point.
    assert sigmoid_weight(0.1) == pytest.approx(0.5)


def test_sigmoid_weight_is_monotonically_decreasing_in_p():
    ps = [1e-6, 1e-3, 1e-1, 0.5, 0.9, 0.999]
    weights = [sigmoid_weight(p) for p in ps]
    assert weights == sorted(weights, reverse=True)


def test_sigmoid_weight_always_in_open_unit_interval():
    for p in [1e-12, 1e-6, 0.01, 0.1, 0.5, 0.9, 0.999999, 1 - 1e-12]:
        w = sigmoid_weight(p)
        assert 0.0 < w < 1.0


def test_specificity_weight_returns_matching_pair():
    s, w = specificity_weight(a_i=4, A_i=5, S=8, M=20)
    assert s == hypergeometric_specificity(a_i=4, A_i=5, S=8, M=20)
    assert w == sigmoid_weight(s)


def test_weighted_hypergeometric_enrichment_matches_unweighted_when_weights_are_binary():
    # With every weight exactly 1.0 (binary/unweighted case), the weighted
    # test must reduce to the plain hypergeometric ORA test: background=20,
    # geneset_size=6, overlap=3 (three of the geneset's members are "hits"),
    # drawn=8 (eight background items are "significant").
    expected = float(hypergeom.sf(3 - 1, 20, 6, 8))
    got = weighted_hypergeometric_enrichment(
        background=20, geneset_size=6, weighted_overlap=3.0, weighted_drawn=8.0
    )
    assert got == pytest.approx(expected)


def test_weighted_hypergeometric_enrichment_rounds_weighted_sums():
    # weighted_overlap/weighted_drawn are fractional (weighted) sums -- must
    # be rounded to the nearest int before feeding the hypergeometric test.
    exact = weighted_hypergeometric_enrichment(
        background=50, geneset_size=10, weighted_overlap=4.0, weighted_drawn=15.0
    )
    rounded_from_fractional = weighted_hypergeometric_enrichment(
        background=50, geneset_size=10, weighted_overlap=3.6, weighted_drawn=14.7
    )
    assert rounded_from_fractional == pytest.approx(exact)
