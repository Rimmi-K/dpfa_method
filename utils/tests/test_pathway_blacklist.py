"""
The config's pathway_filter blacklist: every listed name must exist in the config's pathway graph
(a name of another graph silently filters nothing -- the configs of the KEGG-based graph carried the
curated graph's names until 2026-10-07), and a blacklisted pathway must not appear in any pathway-level output:
the Y_dev and throughput tables, their pages, the class segments, the On/Off debug table and
mc-DPFA's pairs.
"""

import glob
import os

import pandas as pd
import pytest

from dpfa.config_loader import load_config
from dpfa.mcdpfa.core import analyze_mets_turnover
from dpfa.mcdpfa.tests.test_specificity import FakeMetabolite, FakeModel, FakeReaction
from dpfa.rdpfa.pathway_throughput import compute_pathway_throughput, throughput_pages
from dpfa.rdpfa.pathway_ydev import (
    compute_pathway_ydev,
    pathway_class_segments,
    pathway_onoff_debug,
    pathway_pages,
)
from dpfa.utils.pathway_database import PathwayDatabase

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO_ROOT = os.path.dirname(PACKAGE_DIR)
CONFIGS = sorted(glob.glob(os.path.join(PACKAGE_DIR, "input_parameters_*.yaml")))
BLACK = ["Transport and exchange", "Methane metabolism"]


@pytest.mark.parametrize("config_path", CONFIGS, ids=[os.path.basename(c) for c in CONFIGS])
def test_every_blacklisted_name_exists_in_the_configs_graph(config_path):
    config = load_config(config_path)
    if config.pathway_filter.get("mode") != "blacklist":
        pytest.skip("no blacklist")
    graph = os.path.join(REPO_ROOT, config.get_pathway_database_path())
    if not os.path.isdir(graph):
        pytest.skip(f"graph {graph} not in this checkout")
    known = set(PathwayDatabase(graph).get_all_pathways())
    missing = [p for p in config.pathway_filter.get("blacklist", []) if p not in known]
    assert not missing, f"{os.path.basename(config_path)}: blacklisted names not in {graph}: {missing}"


def test_main_configs_point_at_the_main_graph():
    main = [c for c in CONFIGS if "_main_" in os.path.basename(c)]
    assert len(main) == 2
    for path in main:
        graph = load_config(path).get_pathway_database_path()
        assert os.path.basename(os.path.normpath(graph)) == "iJO1366_main", os.path.basename(path)
    assert not [c for c in CONFIGS if "_kegg_" in os.path.basename(c)], "the KEGG configs were renamed to *_main_*"


def test_main_configs_blacklist_is_the_agreed_one():
    expected = {"Transport and exchange", "Carbon fixation by Calvin cycle", "Methane metabolism",
                "Other carbon fixation pathways", "Mycolic acid biosynthesis", "Aflatoxin biosynthesis"}
    main = [c for c in CONFIGS if "_main_" in os.path.basename(c)]
    assert main
    for path in main:
        blacklist = set(load_config(path).pathway_filter.get("blacklist", []))
        assert blacklist == expected, os.path.basename(path)       # "Unannotated reactions" stays ranked


class FakeDB:
    def __init__(self, members):
        self.members = members

    def get_all_pathways(self, exclude_empty=False):
        return list(self.members)

    def get_reactions_for_pathway_group(self, pathway, merging=None):
        names = list((merging or {}).get(pathway, [])) or [pathway]
        return sorted({r for name in names for r in self.members.get(name, [])})

    def get_pathways_for_reaction(self, rxn_id):
        return [p for p, ids in self.members.items() if rxn_id in ids]


@pytest.fixture
def drf():
    rows = []
    for k, pathway in enumerate(["Glycolysis", "Transport and exchange", "Methane metabolism", "Unannotated reactions"]):
        rows += [(f"r{k}a", pathway, "Reversed", None, 1.0, -1.0), (f"r{k}b", pathway, "On", None, 0.0, 2.0),
                 (f"r{k}c", pathway, "Major Increased", 0.6, 1.0, 5.0), (f"r{k}d", pathway, "Off", None, 1.0, 0.0)]
    # a reaction shared by a ranked and a blacklisted pathway keeps counting in the ranked one
    rows.append(("shared", "Glycolysis; Methane metabolism", "Counter Increased", 0.5, 1.0, 2.0))
    df = pd.DataFrame(rows, columns=["reaction_id", "Pathways", "DRF_category", "C_adj", "flux_control", "flux_experimental"])
    df["C_tilde"], df["background_negligible"] = 0.0, False
    members = {}
    for rid, pathways in zip(df.reaction_id, df.Pathways.str.split("; ")):
        for p in pathways:
            members.setdefault(p, []).append(rid)
    return df, FakeDB(members)


def test_blacklisted_pathways_are_in_no_rdpfa_output(drf):
    df, db = drf
    kw = dict(excluded_pathways=BLACK)
    ydev = compute_pathway_ydev(df, db, ydev_threshold=0.5, **kw)
    throughput = compute_pathway_throughput(df, db, **kw)
    outputs = {
        "ydev": set(ydev.Pathways),
        "ydev pages": {p for page in pathway_pages(ydev) for p in page},
        "throughput": set(throughput.Pathways),
        "throughput pages": {p for page in throughput_pages(throughput) for p in page},
        "throughput pages by Delta_F": {p for page in throughput_pages(throughput, by="Delta_F") for p in page},
        "segments": set(pathway_class_segments(df, db, **kw).Pathways),
        "on/off debug": set(pathway_onoff_debug(df, db, **kw).Pathways),
    }
    for name, pathways in outputs.items():
        assert pathways == {"Glycolysis", "Unannotated reactions"}, name
    assert ydev.set_index("Pathways").loc["Glycolysis", "Y_dev"] == pytest.approx(1 + 0.6 + 0.5)


def test_blacklisted_pathways_form_no_mcdpfa_pairs(tmp_path):
    hub, m = FakeMetabolite("hub_c"), FakeMetabolite("m_c")
    names = ["P1", "P2", "P3", "Transport and exchange", "Methane metabolism", "P6"]
    reactions = [FakeReaction(f"R{i}", [hub, m] if i == 6 else [hub]) for i in range(1, 7)]
    db = FakeDB({name: [f"R{i}"] for i, name in enumerate(names, start=1)})
    control = {f"R{i}": 1.0 for i in range(1, 7)}
    experimental = {**{f"R{i}": 2.0 for i in range(1, 6)}, "R6": 1.0}
    drf_df = pd.DataFrame({"reaction_id": [r.id for r in reactions],
                           "DRF_category": ["Expected Increased"] * 5 + ["Minor Increased"]})
    df, _, _ = analyze_mets_turnover(
        model=FakeModel(reactions, [hub, m], fluxes=control),
        model_experimental=FakeModel(reactions, [hub, m], fluxes=experimental),
        model_control=FakeModel(reactions, [hub, m], fluxes=control),
        pathway_db=db, tissue="t", exclude_subsystems=("Unknown",) + tuple(BLACK),
        metabolite_weighting="none", drf_df=drf_df, output_dir=str(tmp_path), f_glob_min=0.1,
    )
    seen = set(df["Metabolic Pathways"])
    assert seen and not seen & set(BLACK)
    for path in glob.glob(str(tmp_path / "**" / "*.csv"), recursive=True):
        text = open(path).read()
        assert not any(name in text for name in BLACK), os.path.basename(path)


def test_mcdpfa_leaves_out_pathways_below_min_reactions():
    """mc-DPFA forms pairs only where r-DPFA ranks: |R(P)| >= pathway_ranking_min_reactions,
    counted over the reactions present in the models."""
    from dpfa.analysis import pathways_below_min_reactions
    db = FakeDB({"Big": ["a", "b", "c"], "Two": ["a", "b"], "One": ["c"], "Half1": ["a", "b"], "Half2": ["c", "d"]})
    in_models = ["a", "b", "c", "d"]
    assert set(pathways_below_min_reactions(db, None, 3, in_models)) == {"Two", "One", "Half1", "Half2"}
    # a merged group is measured as a whole, as r-DPFA does
    assert set(pathways_below_min_reactions(db, {"Halves": ["Half1", "Half2"]}, 3, in_models)) == {"Two", "One"}
    assert pathways_below_min_reactions(db, None, 1, in_models) == []
    # a reaction annotated in the graph but absent from both models does not count
    assert set(pathways_below_min_reactions(db, None, 3, ["a", "b"])) == {"Big", "Two", "One", "Half1", "Half2"}


def test_blacklisted_pathways_are_not_in_the_pathway_flux_tables(drf, tmp_path):
    from dpfa.rdpfa.plots import analyze_pathway_flux_difference, plot_regulation_counts
    df, _ = drf
    os.makedirs(tmp_path / "plots")
    table = analyze_pathway_flux_difference(df, str(tmp_path), "T", threshold=0.0, excluded_pathways=BLACK)
    written = pd.read_csv(tmp_path / "pathway_flux_diff_T.csv")
    assert set(written.Pathways) == {"Glycolysis", "Unannotated reactions"}
    assert not set(table.Pathways) & set(BLACK)
    # the shared reaction still counts in the ranked pathway: |1| * 3 + |1| (shared) on the control side
    assert written.set_index("Pathways").loc["Glycolysis", "flux_control"] == pytest.approx(4.0)
    plot_regulation_counts(df, str(tmp_path), "T", pathways_filter=["Glycolysis"], pathway_flux_diff=table)
    values = pd.read_csv(tmp_path / "pathway_flux_values_T.csv")
    assert not set(values.Pathways) & set(BLACK)
    whitelisted = analyze_pathway_flux_difference(df, str(tmp_path), "W", threshold=0.0, allowed_pathways=["Glycolysis"])
    assert set(whitelisted.Pathways) == {"Glycolysis"}


def test_mcdpfa_reactions_column_is_ordered_by_contribution_then_id(tmp_path):
    """Equal contributions used to come out in set-iteration order, different from run to run."""
    hub = FakeMetabolite("hub_c")
    ids = ["Rz", "Rb", "Ra", "Rc"]
    reactions = [FakeReaction(i, [hub]) for i in ids]
    db = FakeDB({"P": ids})
    control = {i: 1.0 for i in ids}
    experimental = {"Rz": 1.0, "Rb": 1.0, "Ra": 1.0, "Rc": 5.0}
    drf_df = pd.DataFrame({"reaction_id": ids, "DRF_category": ["Unchanged"] * 3 + ["Major Increased"]})
    df, _, _ = analyze_mets_turnover(
        model=FakeModel(reactions, [hub], fluxes=control),
        model_experimental=FakeModel(reactions, [hub], fluxes=experimental),
        model_control=FakeModel(reactions, [hub], fluxes=control),
        pathway_db=db, tissue="t", exclude_subsystems=("Unknown",),
        metabolite_weighting="none", drf_df=drf_df, output_dir=str(tmp_path),
    )
    assert df.loc[df["Metabolic Pathways"] == "P", "Reactions"].iloc[0] == "Rc;Ra;Rb;Rz"
