"""
Unit tests for rdpfa.pathway_ydev -- r-DPFA ranking and significance by Y_P^dev
(Y_P^dev = sum of |C_adj| over Counter + Major + Minor + N_Reversed), and for
plot_regulation_counts drawing any number of pathways (figure height scales with the count).
"""

import os
from unittest.mock import patch

import pandas as pd
import pytest
from PIL import Image

from dpfa.rdpfa.pathway_ydev import (
    compute_pathway_ydev,
    pathway_class_segments,
    pathway_onoff_debug,
    pathway_pages,
    annotate_pathway_selection,
)
from dpfa.rdpfa.plots import (
    PLOT_BASE_HEIGHT_IN,
    PLOT_ROW_HEIGHT_IN,
    _segment_label,
    plot_regulation_counts,
    plot_ydev_pages,
)

class FakePathwayDB:
    def __init__(self, members):
        self.members = members

    def get_reactions_for_pathway_group(self, pathway, merging=None):
        return self.members.get(pathway, [])


def _drf(rows):
    return pd.DataFrame(rows, columns=["reaction_id", "Pathways", "DRF_category", "C_adj",
                                       "flux_control", "flux_experimental"])


def test_covered_pathways_remain_selected_and_a_union_of_paths_does_not_count():
    supports = {
        "first": "a;b",
        "same": "b;a",
        "second": "c;d",
        "union_only": "a;c",
        "covered": "a",
        "also_covered": "c",
        "below_threshold": "a;b;c;d",
    }
    ranking = pd.DataFrame({
        "Pathways": list(supports), "n_reversed": [2, 2, 2, 2, 1, 1, 4],
        "Y_dev": [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 4.0],
        "n_counter": 0, "n_major": 0, "n_minor": 0,
        "significant": [True] * 6 + [False],
    })
    segments = pd.DataFrame({"Pathways": list(supports), "reaction_ids": list(supports.values())})
    result = annotate_pathway_selection(ranking, segments)
    assert result.loc[result.selected, "Pathways"].tolist() == list(supports)[:-1]
    assert result.set_index("Pathways")["covered_by"].dropna().to_dict() == {
        "covered": "first", "also_covered": "second",
    }
    assert result.loc[result.covered_by.notna(), "significant"].all()
    assert result.loc[~result.selected, "page"].isna().all()
    assert not annotate_pathway_selection(ranking, segments, top_k=0).selected.any()


def test_pathway_coverage_requires_higher_score_even_for_a_strict_superset():
    ranking = pd.DataFrame({
        "Pathways": ["higher", "equal_score_subset", "equal_set_lower_score", "lower_score_superset", "empty_set"],
        "Y_dev": [3.0, 3.0, 2.0, 1.0, 0.0],
        "n_reversed": [2, 1, 2, 3, 0], "n_counter": 0, "n_major": 0, "n_minor": 0,
        "significant": True,
    })
    segments = pd.DataFrame({"Pathways": ranking.Pathways.iloc[:4], "reaction_ids": ["a;b", "a", "b;a", "a;b;c"]})
    result = annotate_pathway_selection(ranking, segments, top_k=3)
    assert result.loc[result.selected, "Pathways"].tolist() == ranking.Pathways.tolist()[:3]
    assert result.set_index("Pathways")["covered_by"].dropna().to_dict() == {
        "equal_set_lower_score": "higher", "empty_set": "higher",
    }


@pytest.fixture
def table():
    df = _drf([
        # P1: Major |C_adj| 0.7; Minor 0.15; Expected -> 0 whatever its C_adj; Reversed -> 1
        ("a1", "P1", "Major Increased", 0.7, 1.0, 4.0),
        ("a2", "P1", "Minor Increased", -0.15, 1.0, 1.1),
        ("a3", "P1", "Expected Increased", 0.05, 2.0, 2.7),
        ("a4", "P1", "Reversed", None, 1.0, -1.0),
        # P2: two reversals -> 2.0; On / Off contribute nothing
        ("b1", "P2", "Reversed", None, 1.0, -2.0),
        ("b2", "P2", "Reversed", None, -1.0, 2.0),
        ("b3", "P2", "On", None, 0.0, 1.0),
        ("b4", "P2", "Off", None, 1.0, 0.0),
        # P3: only Expected / Unchanged -> 0
        ("c1", "P3", "Expected Increased", 0.0, 1.0, 1.5),
        ("c2", "P3", "Unchanged", None, 1.0, 1.0),
        ("c3", "P3", "Expected Increased", 0.0, 1.0, 1.5),
        # P4: below min_reactions (2 annotated)
        ("d1", "P4", "Reversed", None, 1.0, -1.0),
    ])
    db = FakePathwayDB({"P1": ["a1", "a2", "a3", "a4"], "P2": ["b1", "b2", "b3", "b4"],
                        "P3": ["c1", "c2", "c3"], "P4": ["d1", "d9"]})
    return compute_pathway_ydev(df, db, min_reactions=3, ydev_threshold=1.0)


def test_ydev_values(table):
    t = table.set_index("Pathways")
    assert t.loc["P1", "D_dev"] == pytest.approx(0.7 + 0.15)
    assert t.loc["P1", "n_reversed"] == 1
    assert t.loc["P1", "Y_dev"] == pytest.approx(1.85)
    assert (t.loc["P1", "n_major"], t.loc["P1", "n_minor"], t.loc["P1", "n_counter"], t.loc["P1", "n_expected"]) == (1, 1, 0, 1)
    assert "Z_p" not in t.columns
    assert t.loc["P2", "Y_dev"] == pytest.approx(2.0)
    assert t.loc["P2", "n_on"] == 1 and t.loc["P2", "n_off"] == 1
    assert t.loc["P3", "Y_dev"] == 0.0


def test_ranking_threshold_and_min_reactions(table):
    assert table["Pathways"].tolist() == ["P2", "P1", "P3"]          # Y_dev desc; P4 has < 3 reactions
    assert table.set_index("Pathways")["significant"].to_dict() == {"P2": True, "P1": True, "P3": False}


def test_flux_shift_columns(table):
    p1 = table.set_index("Pathways").loc["P1"]
    assert p1["flux_control"] == pytest.approx(5.0)
    assert p1["flux_experimental"] == pytest.approx(4.0 + 1.1 + 2.7 + 1.0)
    assert p1["abs_L_P"] == pytest.approx(abs(p1["L_P"]))
    assert p1["flux_difference"] == pytest.approx(p1["flux_experimental"] - p1["flux_control"])


def test_ties_broken_by_abs_L_P():
    df = _drf([
        ("x1", "X", "Reversed", None, 1.0, -1.0), ("x2", "X", "Unchanged", None, 1.0, 1.0),
        ("x3", "X", "Unchanged", None, 1.0, 1.0),
        ("y1", "Y", "Reversed", None, 1.0, -8.0), ("y2", "Y", "Unchanged", None, 1.0, 1.0),
        ("y3", "Y", "Unchanged", None, 1.0, 1.0),
    ])
    db = FakePathwayDB({"X": ["x1", "x2", "x3"], "Y": ["y1", "y2", "y3"]})
    t = compute_pathway_ydev(df, db, min_reactions=3)
    assert t["Pathways"].tolist() == ["Y", "X"]                       # equal Y_dev = 1, |L_P| larger for Y


def test_plot_draws_any_number_of_pathways(tmp_path):
    n = 60
    pathways = [f"P{i:02d}" for i in range(n)]
    df = pd.DataFrame([{"reaction_id": f"R{i}", "Pathways": p, "DRF_category": "Major Increased"}
                       for i, p in enumerate(pathways)])
    pfd = pd.DataFrame([{"Pathways": p, "flux_experimental": 1.0, "flux_control": 1.0, "flux_difference": 1.0 + i}
                        for i, p in enumerate(pathways)])
    seen = {}

    def _capture(*args, **kwargs):
        import matplotlib.pyplot as plt
        fig = plt.gcf()
        seen["labels"] = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        seen["height"] = fig.get_size_inches()[1]

    with patch("matplotlib.pyplot.savefig", side_effect=_capture):
        plot_regulation_counts(df, str(tmp_path), "test", pathways_filter=pathways, pathway_flux_diff=pfd)

    assert seen["labels"] == pathways                                   # all of them, in the given order
    assert seen["height"] == pytest.approx(PLOT_BASE_HEIGHT_IN + PLOT_ROW_HEIGHT_IN * n)


def test_pathway_filter_blacklist_and_whitelist_restrict_the_ranking():
    df = _drf([
        ("a1", "P1", "Major Increased", 0.7, 1.0, 4.0),
        ("b1", "P2", "Reversed", None, 1.0, -2.0),
        ("c1", "P3", "Reversed", None, 1.0, -2.0),
    ])
    db = FakePathwayDB({"P1": ["a1"], "P2": ["b1"], "P3": ["c1"]})
    full = compute_pathway_ydev(df, db, min_reactions=1)
    assert set(full.Pathways) == {"P1", "P2", "P3"}
    assert set(compute_pathway_ydev(df, db, min_reactions=1, excluded_pathways=["P2"]).Pathways) == {"P1", "P3"}
    assert set(compute_pathway_ydev(df, db, min_reactions=1, allowed_pathways=["P2", "P3"]).Pathways) == {"P2", "P3"}


# ---- pages, class segments, On/Off debug table (2026-10-07) ---------------------------------

def _wide():
    rows, members = [], {}
    for i in range(7):                                   # P0 ... P6 with 7, 6, ... 1 reversed reactions
        ids = [f"p{i}r{j}" for j in range(8)]
        members[f"P{i}"] = ids
        rows += [(r, f"P{i}", "Reversed" if j < 7 - i else "Unchanged", None, 1.0, -1.0 if j < 7 - i else 1.0)
                 for j, r in enumerate(ids)]
    return _drf(rows), FakePathwayDB(members)


def test_pages_split_the_significant_pathways_by_their_number_of_informative_reactions():
    """Page 1: more than small_max_drf informative reactions; page 2: at most that many. Both in
    ranking order and of any length (no limit on the number of pathways)."""
    df, db = _wide()                                     # P0 ... P6 have 7 ... 1 informative reactions
    t = compute_pathway_ydev(df, db)
    assert t["Pathways"].tolist() == [f"P{i}" for i in range(7)]
    assert t["page"].tolist() == [1, 1, 1, 1, 2, 2, 2]
    assert pathway_pages(t) == [["P0", "P1", "P2", "P3"], ["P4", "P5", "P6"]]
    assert pathway_pages(t, small_max_drf=1) == [["P0", "P1", "P2", "P3", "P4", "P5"], ["P6"]]
    strict = compute_pathway_ydev(df, db, ydev_threshold=5.0)
    assert strict["page"].isna().tolist() == [False, False, False, True, True, True, True]
    assert pathway_pages(strict) == [["P0", "P1", "P2"]]             # an empty page is left out
    assert pathway_pages(t, small_max_drf=10) == [[f"P{i}" for i in range(7)]]
    assert pathway_pages(t, pathways=["P5", "P0"]) == [["P0"], ["P5"]]


def test_default_small_pathway_limit_and_threshold_are_the_working_values():
    from dpfa.working_values import N_SMALL_DRF, T_Y
    df, db = _wide()
    t = compute_pathway_ydev(df, db)
    n_drf = t[["n_reversed", "n_counter", "n_major", "n_minor"]].sum(axis=1)
    assert ((t["page"] == 1) == (t["significant"] & (n_drf > N_SMALL_DRF))).all()
    assert t.loc[t["Y_dev"] >= T_Y, "significant"].all() and not t.loc[t["Y_dev"] < T_Y, "significant"].any()


def test_class_segments_add_up_to_ydev(table):
    df = _drf([
        ("a1", "P1", "Major Increased", 0.7, 1.0, 4.0), ("a2", "P1", "Minor Increased", -0.15, 1.0, 1.1),
        ("a3", "P1", "Counter Decreased", -0.4, 2.0, 1.0), ("a4", "P1", "Counter Decreased", -0.9, 2.0, 0.1),
        ("a5", "P1", "Reversed", None, 1.0, -1.0), ("a6", "P1", "Expected Increased", 0.05, 1.0, 1.4),
        ("a7", "P1", "On", None, 0.0, 1.0),
    ])
    db = FakePathwayDB({"P1": [f"a{i}" for i in range(1, 8)]})
    seg = pathway_class_segments(df, db).set_index("DRF_class")
    assert list(seg.index) == ["Reversed", "Counter", "Major", "Minor"]
    assert seg.loc["Counter", "reaction_ids"] == "a4;a3"            # largest contribution first
    assert seg.loc["Counter", "sum_u"] == pytest.approx(1.3)
    y = compute_pathway_ydev(df, db).set_index("Pathways").loc["P1", "Y_dev"]
    assert seg["sum_u"].sum() == pytest.approx(y) == pytest.approx(0.7 + 0.15 + 1.3 + 1.0)


def test_onoff_debug_table_and_that_it_does_not_feed_the_score():
    rows = [("b1", "P2", "Reversed", None, 1.0, -2.0), ("b2", "P2", "Unchanged", None, 1.0, 1.0),
            ("b3", "P2", "On", None, 0.0, 1.0), ("b4", "P2", "Off", None, 1.0, 0.0), ("b5", "P2", "On", None, 0.0, 3.0)]
    db = FakePathwayDB({"P2": ["b1", "b2", "b3", "b4", "b5"]})
    d = pathway_onoff_debug(_drf(rows), db).set_index("Pathways").loc["P2"]
    assert (d["N_on"], d["N_off"], d["N_act"]) == (2, 1, 5)
    assert d["S_P"] == pytest.approx(3 / 5)
    assert d["on_ids"] == "b3;b5" and d["off_ids"] == "b4"
    with_switches = compute_pathway_ydev(_drf(rows), db).set_index("Pathways").loc["P2", "Y_dev"]
    without = compute_pathway_ydev(_drf(rows[:2] + [("b3", "P2", "Unchanged", None, 1.0, 1.0)]), db)
    assert with_switches == without.set_index("Pathways").loc["P2", "Y_dev"] == 1.0


def test_ydev_needs_c_adj():
    df = _drf([("a1", "P1", "Major Increased", 0.7, 1.0, 4.0)]).drop(columns="C_adj")
    with pytest.raises(ValueError, match="C_adj"):
        compute_pathway_ydev(df, FakePathwayDB({"P1": ["a1"]}), min_reactions=1)


def test_ydev_page_charts_are_written_one_per_page(tmp_path):
    df = _drf([
        ("a1", "P1", "Counter Increased", 0.9, 1.0, 4.0), ("a2", "P1", "Major Decreased", -0.6, 1.0, 0.2),
        ("b1", "P2", "Reversed", None, 1.0, -2.0), ("b2", "P2", "Minor Decreased", 0.2, 1.0, 0.9),
        ("c1", "P3", "Reversed", None, 1.0, -2.0),
    ])
    db = FakePathwayDB({"P1": ["a1", "a2"], "P2": ["b1", "b2"], "P3": ["c1"]})
    t = compute_pathway_ydev(df, db, min_reactions=1, small_max_drf=1)
    seg = pathway_class_segments(df, db, min_reactions=1)
    pages = pathway_pages(t, small_max_drf=1)
    paths = plot_ydev_pages(seg, pages, str(tmp_path), "t", ydev_threshold=1.0)
    assert [os.path.basename(p) for p in paths] == ["rdpfa_redistr_t.png", "rdpfa_redistr_t_additional.png"]
    assert all(os.path.getsize(p) > 0 for p in paths)
    state_path = plot_regulation_counts(df, str(tmp_path), "t", pathways_filter=pages[0])
    with Image.open(paths[0]) as redistribution, Image.open(state_path) as state:
        assert redistribution.size == state.size
    # every reaction id is written, none is replaced by "+n"
    assert _segment_label("r1;r2;r3;r4;r5;r6") == "r1, r2, r3, r4, r5, r6"
    # the chart's segments: Major and Minor per direction, the sums still add up to Y_dev
    split = pathway_class_segments(df, db, min_reactions=1, split_direction=True)
    assert set(split.DRF_class) == {"Counter Increased", "Major Decreased", "Reversed", "Minor Decreased"}
    assert split.groupby("Pathways").sum_u.sum().round(9).to_dict() == seg.groupby("Pathways").sum_u.sum().round(9).to_dict()
    paths = plot_ydev_pages(split, pathway_pages(t, small_max_drf=1), str(tmp_path), "t", ydev_threshold=1.0)
    assert all(os.path.getsize(p) > 0 for p in paths)


def test_inactive_reactions_reach_the_drf_and_min_reactions_counts_the_models(tmp_path):
    """Regression (results/main_tinit, Gluconate, Pentose and glucuronate interconversions): a
    reaction inactive in both models is Unchanged in the DRF table, the class counts add up to
    n_reactions, and min_reactions counts the reactions present in the models, not the graph."""
    from dpfa.utils.flux_utils import create_DRF, ratio_fluxes
    pd.DataFrame({"reaction_id": ["r1", "r2", "r3", "s1"], "flux": [1.0, 0.0, 0.0, 1.0]}).to_csv(tmp_path / "c.csv", index=False)
    pd.DataFrame({"reaction_id": ["r1", "r2", "r3", "s1"], "flux": [3.0, 0.0, 0.0, 2.0]}).to_csv(tmp_path / "e.csv", index=False)
    drf = create_DRF(ratio_fluxes(str(tmp_path / "c.csv"), str(tmp_path / "e.csv"), str(tmp_path / "r.csv")))
    assert set(drf["reaction_id"]) == {"r1", "r2", "r3", "s1"}
    assert (drf.set_index("reaction_id").loc[["r2", "r3"], "DRF_category"] == "Inactive").all()
    drf["Pathways"] = drf["reaction_id"].map({"r1": "P", "r2": "P", "r3": "P", "s1": "Q"})
    # P: 3 of its 19 graph reactions are in the models; Q: 1 of 5 -> below min_reactions
    db = FakePathwayDB({"P": ["r1", "r2", "r3"] + [f"x{i}" for i in range(16)], "Q": ["s1", "y1", "y2", "y3", "y4"]})
    t = compute_pathway_ydev(drf, db, min_reactions=3).set_index("Pathways")
    assert list(t.index) == ["P"]
    assert (t.loc["P", "n_reactions"], t.loc["P", "n_reactions_graph"], t.loc["P", "n_active"]) == (3, 19, 1)
    counts = ["n_reversed", "n_counter", "n_major", "n_minor", "n_expected", "n_on", "n_off", "n_unchanged", "n_inactive"]
    assert t.loc["P", counts].sum() == t.loc["P", "n_reactions"]
