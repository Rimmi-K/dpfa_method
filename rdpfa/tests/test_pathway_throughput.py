"""
Unit tests for rdpfa.pathway_throughput -- the centred pathway throughput: the relative
Lambda_P, the absolute Delta_F_P, the share change Delta_s_P, their rankings and pages.
"""

import math
import os

import numpy as np
import pandas as pd
import pytest

from dpfa.rdpfa.pathway_throughput import (
    background_ratio,
    centred_throughput,
    compute_pathway_throughput,
    save_pathway_scores,
    throughput_pages,
)
from dpfa.rdpfa.plots import plot_throughput_pages
from dpfa.working_values import T_L

C_TILDE = 0.2
RHO = background_ratio(C_TILDE)          # 1.5


class FakePathwayDB:
    def __init__(self, members):
        self.members = members

    def get_reactions_for_pathway_group(self, pathway, merging=None):
        return self.members.get(pathway, [])


def _table(**kwargs):
    rows = [
        # P_on: no control flux at all -> Lambda = +1
        ("a1", "P_on", "On", 0.0, 2.0), ("a2", "P_on", "On", 0.0, 1.0), ("a3", "P_on", "On", 0.0, 0.5),
        # P_bg: rho_P = rho~ exactly -> Lambda = 0, Delta_F = 0
        ("b1", "P_bg", "Expected Increased", 2.0, 3.0), ("b2", "P_bg", "Expected Increased", -4.0, -6.0),
        ("b3", "P_bg", "Unchanged", 0.0, 0.0),
        # P_mix: On and Off reactions count in F
        ("c1", "P_mix", "Off", 5.0, 0.0), ("c2", "P_mix", "On", 0.0, 1.0), ("c3", "P_mix", "Major Increased", 1.0, 4.0),
        # P_big: a small relative, large absolute change
        ("d1", "P_big", "Minor Increased", 100.0, 180.0), ("d2", "P_big", "Minor Increased", 100.0, 180.0),
        ("d3", "P_big", "Unchanged", 0.0, 0.0),
        # P_dead: no flux in either condition -> inactive, left out
        ("e1", "P_dead", "Unchanged", 0.0, 0.0), ("e2", "P_dead", "Unchanged", 0.0, 0.0),
        ("e3", "P_dead", "Unchanged", 0.0, 0.0),
        # P_small: below min_reactions
        ("f1", "P_small", "On", 0.0, 1.0),
    ]
    df = pd.DataFrame(rows, columns=["reaction_id", "Pathways", "DRF_category", "flux_control", "flux_experimental"])
    df["C_tilde"] = C_TILDE
    df["background_negligible"] = False
    members = df.groupby("Pathways")["reaction_id"].apply(list).to_dict()
    return compute_pathway_throughput(df, FakePathwayDB(members), **kwargs)


def test_background_ratio():
    assert RHO == pytest.approx(1.5)
    assert background_ratio(float("nan")) == 1.0


def test_no_control_flux_gives_plus_one():
    t = _table().set_index("Pathways")
    assert t.loc["P_on", "Lambda_P"] == 1.0
    assert math.isinf(t.loc["P_on", "rho_P"]) and math.isnan(t.loc["P_on", "L_P"])
    assert centred_throughput(1e-3, 0.0, RHO) == 1.0


def test_background_pathway_is_zero_in_both_forms():
    t = _table().set_index("Pathways")
    assert t.loc["P_bg", "rho_P"] == pytest.approx(RHO)
    assert t.loc["P_bg", "Lambda_P"] == pytest.approx(0.0, abs=1e-12)
    assert t.loc["P_bg", "Delta_F"] == pytest.approx(0.0, abs=1e-12)


def test_relative_is_absolute_over_the_centred_total():
    t = _table()
    assert np.allclose(t["Lambda_P"], t["Delta_F"] / (t["flux_experimental"] + RHO * t["flux_control"]))
    assert np.allclose(t["abs_Delta_F"], t["Delta_F"].abs())


def test_tanh_relation_with_raw_shift():
    t = _table()
    both = t[t["L_P"].notna()]
    assert len(both) >= 3
    assert np.allclose(both["Lambda_P"], np.tanh(0.5 * math.log(2) * (both["L_P"] - math.log2(RHO))))


def test_on_off_reactions_count_in_the_totals():
    t = _table().set_index("Pathways")
    assert t.loc["P_mix", "flux_control"] == 6.0 and t.loc["P_mix", "flux_experimental"] == 5.0
    assert t.loc["P_mix", "n_on"] == 1 and t.loc["P_mix", "n_off"] == 1
    assert t.loc["P_mix", "L_P"] == pytest.approx(math.log2(5 / 6))


def test_inactive_and_small_pathways_are_left_out():
    assert set(_table()["Pathways"]) == {"P_on", "P_bg", "P_mix", "P_big"}


def test_share_change_needs_no_background_and_sums_to_zero():
    t = _table()
    assert t["Delta_s"].sum() == pytest.approx(0.0, abs=1e-12)
    other = _table(rho_tilde=3.0)
    assert np.allclose(t.set_index("Pathways")["Delta_s"], other.set_index("Pathways")["Delta_s"].reindex(t["Pathways"]))
    row = t.set_index("Pathways").loc["P_on"]
    assert row["Delta_s"] == pytest.approx(3.5 / t["flux_experimental"].sum())


def test_two_rankings_and_pages_without_threshold():
    assert T_L is None
    t = _table(n_max=2)
    assert t["Pathways"].tolist()[0] == "P_on"                      # |Lambda| = 1
    assert t["abs_Lambda_P"].is_monotonic_decreasing
    assert t["significant"].isna().all()
    assert t["page"].tolist() == [1, 1, 2, 2]
    assert throughput_pages(t, 2) == [t["Pathways"].tolist()[:2], t["Pathways"].tolist()[2:]]
    by_delta = throughput_pages(t, 2, by="Delta_F")
    assert by_delta[0][0] == "P_big"                                # the largest absolute change
    assert t.set_index("Pathways").loc["P_big", "rank_Delta_F"] == 1
    assert sorted(t["rank_Delta_F"]) == [1, 2, 3, 4]


def test_threshold_pages_only_the_significant():
    t = _table(lambda_threshold=0.5, n_max=10)
    assert t.loc[t["significant"], "Pathways"].tolist() == ["P_on"]
    assert t["page"].notna().sum() == 1
    assert t["page_Delta_F"].notna().all()


def test_rho_override_and_missing_background():
    t = _table(rho_tilde=1.0).set_index("Pathways")
    assert t.loc["P_bg", "Lambda_P"] == pytest.approx(0.2)
    df = pd.DataFrame({"reaction_id": ["a"], "Pathways": ["P"], "DRF_category": ["On"],
                       "flux_control": [0.0], "flux_experimental": [1.0]})
    with pytest.raises(ValueError):
        compute_pathway_throughput(df, FakePathwayDB({"P": ["a", "b", "c"]}))


def test_files_and_one_chart_per_page(tmp_path):
    t = _table(n_max=3)
    save_pathway_scores(t, str(tmp_path), "T")
    assert len(pd.read_csv(tmp_path / "pathway_scores_T.csv")) == 4
    assert len(pd.read_csv(tmp_path / "pathway_scores_selected_T.csv")) == 4
    paths = plot_throughput_pages(t, throughput_pages(t, 3), str(tmp_path), "T")
    assert [os.path.basename(p) for p in paths] == ["pathway_scores_T_page1.png", "pathway_scores_T_page2.png"]
    paths = plot_throughput_pages(t, throughput_pages(t, 3, by="Delta_F"), str(tmp_path), "T",
                                  file_stem="pathway_scores_deltaF", value="Delta_F")
    assert len(paths) == 2 and all(os.path.exists(p) for p in paths)
