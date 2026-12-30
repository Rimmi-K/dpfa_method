"""Check reaction classification and informative categories."""

import pandas as pd
import pytest

from dpfa.utils.flux_utils import (
    DRF_CATEGORIES,
    DRF_NO_SIGNAL_CATEGORIES,
    DRF_SIGNIFICANT_CATEGORIES,
    create_DRF,
    is_drf_informative,
    is_drf_significant,
)


def test_significant_categories():
    for category in ("Major Increased", "Major Decreased", "Minor Increased", "Minor Decreased",
                     "Counter Increased", "Counter Decreased", "Reversed"):
        assert is_drf_significant(category) is True
        assert is_drf_informative(category) is True


def test_no_signal_categories():
    for category in ("Unchanged", "Inactive", "Expected Increased", "Expected Decreased", "On", "Off",
                     "Increased", "Decreased"):  # the pre-2026-09-24 names aren't significant anymore
        assert is_drf_significant(category) is False


def test_informative_and_non_informative_partition_every_category():
    from dpfa.utils.flux_utils import DRF_INFORMATIVE_CATEGORIES, DRF_NON_INFORMATIVE_CATEGORIES
    assert set(DRF_NON_INFORMATIVE_CATEGORIES) == {"On", "Off", "Unchanged", "Expected Increased", "Expected Decreased"}
    assert set(DRF_INFORMATIVE_CATEGORIES) & set(DRF_NON_INFORMATIVE_CATEGORIES) == set()
    assert set(DRF_INFORMATIVE_CATEGORIES) | set(DRF_NON_INFORMATIVE_CATEGORIES) | {"Inactive"} == set(DRF_CATEGORIES)
    assert DRF_SIGNIFICANT_CATEGORIES == DRF_INFORMATIVE_CATEGORIES


def test_categories_partition_is_disjoint():
    assert set(DRF_SIGNIFICANT_CATEGORIES) & set(DRF_NO_SIGNAL_CATEGORIES) == set()


def test_unknown_or_missing_value_is_conservatively_not_significant():
    assert is_drf_significant("SomeFutureCategory") is False
    assert is_drf_significant(None) is False


def _create_drf_result(epsilon=1e-6):
    df = pd.DataFrame([
        # Active on both sides, unchanged (C_r = 0) -- the only continuous row.
        {"reaction_id": "R_SAME", "flux_control": 1.0, "flux_experimental": 1.0},
        # One side near-zero (below epsilon) but not exactly 0, other side
        # clearly active -> must be On/Off, same as the exact-zero case.
        {"reaction_id": "R_ON", "flux_control": 1e-9, "flux_experimental": 5.0},
        {"reaction_id": "R_OFF", "flux_control": 5.0, "flux_experimental": 1e-9},
        # Both sides near-zero (below epsilon) but neither exactly 0 -- no
        # signal on either side -- must collapse into "Unchanged", not a
        # separate "Inactive" category.
        {"reaction_id": "R_BOTH_NEAR_ZERO", "flux_control": 1e-9, "flux_experimental": 2e-9},
        # Both clearly active, opposite sign -> Reversed.
        {"reaction_id": "R_REVERSED", "flux_control": -3.0, "flux_experimental": 3.0},
    ])
    return create_DRF(df, epsilon=epsilon).set_index("reaction_id")


def test_create_drf_one_sided_near_zero_is_on_or_off():
    result = _create_drf_result()
    assert result.loc["R_ON", "DRF_category"] == "On"
    assert result.loc["R_OFF", "DRF_category"] == "Off"


def test_create_drf_both_sides_near_zero_is_inactive():
    result = _create_drf_result()
    assert result.loc["R_BOTH_NEAR_ZERO", "DRF_category"] == "Inactive"


def test_create_drf_reversed_still_detected_with_epsilon_masks():
    result = _create_drf_result()
    assert result.loc["R_REVERSED", "DRF_category"] == "Reversed"


def test_create_drf_reports_inactive_as_excluded_state():
    result = _create_drf_result()
    assert "Inactive" in set(result["DRF_category"])
    assert set(result["DRF_category"]).issubset(set(DRF_CATEGORIES))


# --------------------------------------------------------------------------
# solve_fluxes: pFBA by default (deterministic solution on a degenerate optimum)
# --------------------------------------------------------------------------
def _degenerate_model():
    """A -> B via either a direct step (R_direct) or a two-step detour (R_1, R_2);
    the objective (EX_B) is the same on both routes, so plain FBA may pick either."""
    import cobra

    m = cobra.Model("toy")
    a, b, c = cobra.Metabolite("A"), cobra.Metabolite("B"), cobra.Metabolite("C")
    rxns = {
        "EX_A": ({a: 1}, (0, 10)),
        "R_direct": ({a: -1, b: 1}, (0, 1000)),
        "R_1": ({a: -1, c: 1}, (0, 1000)),
        "R_2": ({c: -1, b: 1}, (0, 1000)),
        "EX_B": ({b: -1}, (0, 1000)),
    }
    for rid, (stoich, bounds) in rxns.items():
        r = cobra.Reaction(rid, lower_bound=bounds[0], upper_bound=bounds[1])
        r.add_metabolites(stoich)
        m.add_reactions([r])
    m.objective = "EX_B"
    return m


def test_solve_fluxes_default_is_pfba_and_picks_minimal_total_flux():
    from dpfa.utils.flux_utils import FLUX_METHOD_DEFAULT, solve_fluxes

    assert FLUX_METHOD_DEFAULT == "pfba"
    f = solve_fluxes(_degenerate_model())
    assert f["EX_B"] == pytest.approx(10.0)
    assert f["R_direct"] == pytest.approx(10.0)          # the shorter route
    assert f["R_1"] == pytest.approx(0.0) and f["R_2"] == pytest.approx(0.0)


def test_solve_fluxes_fba_and_unknown_method():
    from dpfa.utils.flux_utils import solve_fluxes

    assert solve_fluxes(_degenerate_model(), "fba")["EX_B"] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        solve_fluxes(_degenerate_model(), "fva")
