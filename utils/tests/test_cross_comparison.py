"""Unit tests for utils.cross_comparison -- the pathway x comparison views and the On/Off switch table."""

import pandas as pd
import pytest

from dpfa.utils.cross_comparison import build_scc_map, build_switch_table, build_ydev_map, comparison_labels


def test_comparison_labels_strip_the_common_prefix():
    assert comparison_labels(["Ecoli_G_Acetate", "Ecoli_G_Fructose"]) == {"Ecoli_G_Acetate": "Acetate", "Ecoli_G_Fructose": "Fructose"}
    assert comparison_labels(["only_one"]) == {"only_one": "only_one"}


def test_ydev_map_keeps_pathways_significant_somewhere():
    a = pd.DataFrame({"Pathways": ["P1", "P2", "P3"], "Y_dev": [3.0, 0.2, 0.0], "significant": [True, False, False]})
    b = pd.DataFrame({"Pathways": ["P1", "P2"], "Y_dev": [0.5, 4.0], "significant": [False, True]})
    y, sig = build_ydev_map({"A": a, "B": b})
    assert list(y.index) == ["P2", "P1"]                     # ordered by the largest Y_dev; P3 never significant
    assert y.loc["P1", "B"] == 0.5 and not sig.loc["P1", "B"] and sig.loc["P1", "A"]


def test_scc_map_is_the_signed_median_of_passing_graded_pairs():
    def table(values, passes, cls="graded"):
        return pd.DataFrame({"Metabolic Pathways": ["P1"] * len(values), "SCC_adj": values, "passes": passes,
                             "pair_class": [cls] * len(values)})
    a = table([0.4, 0.6, -0.9], [True, True, False])          # the failing pair is ignored
    b = table([-0.5], [True])                                # a single passing pair: below min_pairs
    med, cnt = build_scc_map({"A": a, "B": b}, min_pairs=2)
    assert med.loc["P1", "A"] == pytest.approx(0.5)
    assert pd.isna(med.loc["P1", "B"]) and cnt.loc["P1", "B"] == 1


def test_ydev_map_keeps_covered_pathways_selected():
    a = pd.DataFrame({
        "Pathways": ["subset", "cover"], "Y_dev": [2.0, 3.0], "significant": [True, True],
        "selected": [True, True], "covered_by": ["cover", None],
    })
    b = pd.DataFrame({
        "Pathways": ["subset"], "Y_dev": [2.5], "significant": [True],
        "selected": [True], "covered_by": [None],
    })
    values, selected = build_ydev_map({"A": a, "B": b})
    assert values.loc["subset", "A"] == 2.0
    assert values.loc["subset", "B"] == 2.5
    assert selected.loc["subset"].tolist() == [True, True]


def test_switch_table_flags_switches_shared_by_few_comparisons():
    def drf(cats):
        return pd.DataFrame({"reaction_id": list(cats), "DRF_category": list(cats.values()), "Pathways": "P"})
    tables = {
        "A": drf({"ENTRY_A": "On", "COMMON": "Off", "FLIP": "On", "X": "Major Increased"}),
        "B": drf({"COMMON": "Off", "FLIP": "Off", "X": "Expected Decreased"}),
        "C": drf({"COMMON": "Off", "X": "Unchanged"}),
    }
    sw = build_switch_table(tables, max_shared=2).set_index(["comparison", "reaction_id"])
    assert bool(sw.loc[("A", "ENTRY_A"), "specific"]) is True and sw.loc[("A", "ENTRY_A"), "n_comparisons_same_switch"] == 1
    assert bool(sw.loc[("A", "COMMON"), "specific"]) is False and sw.loc[("A", "COMMON"), "n_comparisons_same_switch"] == 3
    # FLIP is On in A and Off in B: opposite switches are not "the same way"
    assert sw.loc[("A", "FLIP"), "n_comparisons_same_switch"] == 1 and sw.loc[("B", "FLIP"), "switch"] == "Off"
    assert ("A", "X") not in sw.index                       # not an On/Off reaction


def test_onoff_pathway_debug_marks_switches_unique_to_one_comparison():
    from dpfa.utils.cross_comparison import build_onoff_pathway_debug

    def drf(cats):
        return pd.DataFrame({"reaction_id": list(cats), "DRF_category": list(cats.values()), "Pathways": "P"})

    sw = build_switch_table({"A": drf({"r1": "On", "r2": "Off", "r3": "Unchanged"}),
                             "B": drf({"r1": "On", "r2": "Unchanged", "r3": "Off"})})
    row = dict(Pathways="P", N_act=4, S_P=0.5)
    debug = {"A": pd.DataFrame([dict(row, N_on=1, N_off=1, on_ids="r1", off_ids="r2")]),
             "B": pd.DataFrame([dict(row, N_on=1, N_off=1, on_ids="r1", off_ids="r3"),
                                dict(Pathways="Q", N_on=0, N_off=0, N_act=3, S_P=0.0, on_ids="", off_ids="")])}
    out = build_onoff_pathway_debug(debug, sw).set_index(["comparison", "Pathways"])
    assert list(out.index) == [("A", "P"), ("B", "P")]              # Q has no On/Off reaction
    assert out.loc[("A", "P"), "unique_ids"] == "r2"                # r1 is On in both comparisons
    assert out.loc[("B", "P"), "unique_ids"] == "r3"
    assert out["unique_to_one_comparison"].all() and out["n_unique"].tolist() == [1, 1]
