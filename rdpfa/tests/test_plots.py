"""
Unit tests for rdpfa.plots bugs reported by the user:

1. _explode_pathways's " / " -> ";" normalization treated " / " as a second
   pathway-list delimiter, but at least one real pathway name in this model's
   own database ("Lipopolysaccharide Biosynthesis / Recycling") contains " / "
   as part of its own name -- it was getting silently shredded into two bogus
   fragment pathways everywhere _explode_pathways is used (rank_pathways_
   lexicographic, pathway_flux_diff, rdpfa.pathway_significance,
   plot_regulation_counts, ...), so the real pathway never appeared under its
   own name anywhere downstream.

2. rank_pathways_lexicographic's f_P/n_drf must exclude non-significant DRF
   categories (utils.flux_utils.DRF_SIGNIFICANT_CATEGORIES), not just
   `!= "Unchanged"` -- see utils/tests/test_flux_utils.py for why
   utils.flux_utils.create_DRF() itself never actually produces a value
   outside Increased/Decreased/Unchanged/Reversed/Off/On (no separate
   "Inactive"/no-signal-on-either-side category), and rdpfa/plots.py's own
   color_dict is intentionally exhaustive over exactly those 6.

3. plot_regulation_counts used to silently let an empty pathway_order (e.g.
   pathways_filter=[], an empty-but-not-None list -- exactly what
   analysis.py's ranked_pathway_order becomes when nothing survives r-DPFA
   significance filtering for a tissue) fall all the way through to
   plt.savefig(), producing a technically-valid but visually blank/broken
   rdpfa_<tissue>.png with no bars or y-ticks -- easy to mistake for "the
   chart isn't being built at all". It now logs a clear warning and returns
   without writing a file instead.

4. plot_regulation_counts's own flux_diff_threshold parameter (a raw,
   unnormalized |flux_difference| cutoff, independent of r-DPFA's actual
   significance/ranking metrics) used to be able to cut a pathway ranked #1
   by f_P just because its total pathway-level flux happens to be small in
   absolute terms -- removed entirely; the chart now always shows exactly
   pathways_filter (typically rdpfa_summary_<tissue>.csv's own pathway set).
"""

from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from dpfa.profile_figure import plot_combined_profiles
from dpfa.rdpfa.plots import _explode_pathways, plot_regulation_counts, rank_pathways_lexicographic


def test_explode_pathways_preserves_slash_in_pathway_name():
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "Lipopolysaccharide Biosynthesis / Recycling"},
    ])
    exploded = _explode_pathways(df)
    assert list(exploded["Pathways"]) == ["Lipopolysaccharide Biosynthesis / Recycling"]


def test_explode_pathways_still_splits_on_semicolon():
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "Glycolysis; Pentose Phosphate Pathway"},
    ])
    exploded = _explode_pathways(df)
    assert set(exploded["Pathways"]) == {"Glycolysis", "Pentose Phosphate Pathway"}


class _FakePathwayDB:
    """get_reactions_for_pathway_group returns >= min_reactions reactions for
    every pathway asked about, so rank_pathways_lexicographic's min_reactions
    filter never interferes with these tests."""

    def get_reactions_for_pathway_group(self, pathway, pathway_merging=None):
        return {"R1", "R2", "R3"}


def test_rank_pathways_lexicographic_excludes_inactive_from_f_p():
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "A", "DRF_category": "Major Increased"},
        {"reaction_id": "R2", "Pathways": "A", "DRF_category": "Inactive"},
        {"reaction_id": "R3", "Pathways": "A", "DRF_category": "Unchanged"},
    ])
    ranking = rank_pathways_lexicographic(df, pathway_flux_diff=None, pathway_db=_FakePathwayDB(), min_reactions=1)
    row = ranking.set_index("Pathways").loc["A"]
    assert row["n_drf"] == 1  # only R1 (Increased); R2 (Inactive) and R3 (Unchanged) don't count
    assert row["f_P"] == pytest.approx(1 / 3)


def test_rank_pathways_lexicographic_reports_drf_category_counts():
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "A", "DRF_category": "Major Increased"},
        {"reaction_id": "R2", "Pathways": "A", "DRF_category": "Major Increased"},
        {"reaction_id": "R3", "Pathways": "A", "DRF_category": "On"},
    ])
    ranking = rank_pathways_lexicographic(df, pathway_flux_diff=None, pathway_db=_FakePathwayDB(), min_reactions=1)
    row = ranking.set_index("Pathways").loc["A"]
    assert row["n_increased"] == 2
    assert row["n_decreased"] == 0
    assert row["n_on"] == 1
    assert row["n_off"] == 0
    # No pathway in this table ever has a Reversed reaction -> the column is
    # dropped entirely rather than kept as an always-0 column.
    assert "n_reversed" not in ranking.columns


def test_rank_pathways_lexicographic_keeps_n_reversed_when_present():
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "A", "DRF_category": "Major Increased"},
        {"reaction_id": "R2", "Pathways": "A", "DRF_category": "Reversed"},
        {"reaction_id": "R3", "Pathways": "B", "DRF_category": "On"},
    ])
    ranking = rank_pathways_lexicographic(df, pathway_flux_diff=None, pathway_db=_FakePathwayDB(), min_reactions=1)
    assert "n_reversed" in ranking.columns
    by_pathway = ranking.set_index("Pathways")
    assert by_pathway.loc["A", "n_reversed"] == 1
    assert by_pathway.loc["B", "n_reversed"] == 0


def test_plot_regulation_counts_skips_and_warns_on_empty_pathways_filter(tmp_path, caplog):
    """pathways_filter=[] (empty list, not None -- what analysis.py's
    ranked_pathway_order becomes when nothing survives significance filtering)
    must not produce a blank rdpfa_<tissue>.png."""
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "A", "DRF_category": "Major Increased"},
    ])
    with caplog.at_level("WARNING"):
        plot_regulation_counts(df, str(tmp_path), "test", pathways_filter=[])

    assert not (tmp_path / "plots" / "rdpfa_test.png").exists()
    assert any("no pathways to plot" in r.message for r in caplog.records)


def test_plot_regulation_counts_warns_on_pathways_filter_name_mismatch(tmp_path, caplog):
    """pathways_filter has entries, but none of them match df's own Pathways
    values -- worth a distinct warning (name mismatch) from "nothing was
    significant"."""
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "A", "DRF_category": "Major Increased"},
    ])
    with caplog.at_level("WARNING"):
        plot_regulation_counts(df, str(tmp_path), "test", pathways_filter=["Totally Different Pathway"])

    assert any("name mismatch" in r.message or "none of" in r.message for r in caplog.records)


def test_plot_regulation_counts_shows_all_pathways_regardless_of_flux_magnitude(tmp_path):
    """Regression test (2026-09-09, session_012s73cnrFa5vNWAANfhkjqE): a
    pathway ranked #1 by f_P but with a small absolute flux_difference (e.g.
    Fructose's "Tyrosine, Tryptophan, and Phenylalanine Metabolism") used to
    be cut from the chart by a separate flux_diff_threshold filter, even
    though it's present in rdpfa_summary_<tissue>.csv and pathways_filter.
    That filter is gone -- pathways_filter alone decides what's plotted."""
    df = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "A", "DRF_category": "Major Increased"},
        {"reaction_id": "R2", "Pathways": "B", "DRF_category": "Major Increased"},
    ])
    pathway_flux_diff = pd.DataFrame([
        {"Pathways": "A", "flux_experimental": 1.0, "flux_control": 1.0, "flux_difference": 5.0},
        {"Pathways": "B", "flux_experimental": 1.0, "flux_control": 1.0, "flux_difference": 0.01},
    ])
    captured_labels = []

    def _capture_and_savefig(*args, **kwargs):
        import matplotlib.pyplot as plt
        fig = plt.gcf()
        captured_labels.append([t.get_text() for t in fig.axes[0].get_yticklabels()])

    with patch("matplotlib.pyplot.savefig", side_effect=_capture_and_savefig):
        plot_regulation_counts(
            df, str(tmp_path), "test", pathways_filter=["A", "B"],
            pathway_flux_diff=pathway_flux_diff,
        )

    assert captured_labels, "plot_regulation_counts never reached savefig"
    assert set(captured_labels[0]) == {"A", "B"}


def test_combined_profiles_share_pathway_order_and_class_colors(tmp_path):
    drf = pd.DataFrame([
        {"reaction_id": "R1", "Pathways": "First", "DRF_category": "Reversed"},
        {"reaction_id": "R2", "Pathways": "Second", "DRF_category": "On"},
    ])
    segments = pd.DataFrame([
        {"Pathways": "First", "DRF_class": "Reversed", "sum_u": 7.7, "reaction_ids": "R1;R3"},
        {"Pathways": "First", "DRF_class": "Counter Increased", "sum_u": 0.001, "reaction_ids": "R4"},
    ])
    heatmap = pd.DataFrame({"Citrate": [0.0, np.nan]}, index=["First", "Second"])
    shifts = pd.DataFrame({"Pathways": ["First", "Second"], "flux_difference": [2.0, -3.0]})
    with patch.object(Figure, "savefig", autospec=True) as save:
        plot_combined_profiles(tmp_path / "combined.png", drf, segments, ["First", "Second"], shifts, heatmap,
                               covered_pathways={"First"})

    redistribution, context, legend, map_ax, _ = save.call_args.args[0].axes
    assert redistribution.get_shared_y_axes().joined(redistribution, context)
    assert [tick.get_text() for tick in redistribution.get_yticklabels()] == ["First *", "Second"]
    assert "* Informative DRFs covered" in redistribution.get_xlabel()
    assert [tick.get_text() for tick in map_ax.get_yticklabels()] == ["First"]
    assert not context.get_yticklabels()
    assert map_ax.collections[0].get_array().ravel().tolist() == [0.0]
    assert redistribution.patches[0].get_facecolor() == context.patches[0].get_facecolor()
    assert [text.get_text() for text in legend.get_legend().get_texts()] == ["Reversed", "Counter Increased", "On"]
    assert redistribution.get_xlim() == (0, 8.5)
    assert context.get_title(loc="left") == "B   r-DPFA: Pathway state profile"
    assert [(label.get_text(), label.get_color()) for label in context.texts] == [
        ("+2.00", "darkred"), ("-3.00", "darkblue"),
    ]
    inside, outside = redistribution.texts
    assert inside.get_text() == "R1, R3" and inside.get_position() == (3.85, 0)
    assert outside.get_text() == "R4" and outside.get_position()[0] > 7.701
