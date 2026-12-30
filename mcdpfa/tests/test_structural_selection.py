"""Production selection regressions: inactive structure, IDs, empty data and preservation."""
from types import SimpleNamespace
import pandas as pd
import pytest
from dpfa.mcdpfa.core import (build_structural_membership, annotate_metabolite_selection,
    export_selection_tables, turnover_map_pages, SELECTION_VERSION)
from dpfa.mcdpfa.plots import merge_identical_metabolites


def fixture():
    model={'metabolites':[{'id':'m_c','name':'M','compartment':'c'},{'id':'m_p','name':'M','compartment':'p'},
                          {'id':'z_c','name':'Z','compartment':'c'}],
           'reactions':[{'id':'r1','lower_bound':0,'upper_bound':0,'metabolites':{'m_c':-1,'m_p':1}},
                        {'id':'r2','lower_bound':0,'upper_bound':0,'metabolites':{'m_c':-1,'z_c':1,'m_p':0}}]}
    pairs=pd.DataFrame({'metabolite_id':['m_c','m_p'],'Pathway Group':['P1','P1'],
                        'pair_class':['graded','graded'],'SCC_adj':[.2,.4],'f_glob':[.077,.1],'passes':[True,True]})
    return model,pairs


def test_structural_linking_keeps_zero_flux_pair_and_compartments():
    model,pairs=fixture()
    membership=build_structural_membership(model,model,{'r1':['P1'],'r2':['P2']}.get,['P1','P2'])
    annotated,classes=annotate_metabolite_selection(pairs,membership,['P1','P2'])
    node=classes.set_index('metabolite_id')
    assert len(membership)==4 and len(node)==3
    assert node.at['m_c','candidate'] and not node.at['m_c','linking']
    assert node.at['m_p','candidate'] and not node.at['m_p','linking']
    assert not node.at['z_c','candidate'] and node.at['z_c','n_selected_pathways']==1
    assert annotated.selected_metabolite.tolist()==[False,False]
    pd.testing.assert_frame_equal(annotated[pairs.columns],pairs)


def test_empty_quantitative_table_preserves_pathway_members():
    model,pairs=fixture()
    membership=build_structural_membership(model,None,{'r1':['P1'],'r2':['P2']}.get)
    annotated,classes=annotate_metabolite_selection(pairs.iloc[:0],membership)
    assert len(classes)==3 and not classes.candidate.any() and classes.linking.sum()==0
    assert annotated.empty  # no artificial rows with zero quantitative scores


def test_empty_selected_set_does_not_fall_back_to_all_pathways():
    model,pairs=fixture()
    membership=build_structural_membership(model,model,{'r1':['P1'],'r2':['P2']}.get,[])
    _,classes=annotate_metabolite_selection(pairs,membership,[])
    assert membership.empty and classes.empty


def test_candidate_outside_structure_is_reported():
    model,pairs=fixture();membership=build_structural_membership(model,model,{}.get)
    with pytest.raises(ValueError,match='outside'):
        annotate_metabolite_selection(pairs,membership)


def test_json_and_cobra_object_protocols_produce_same_membership():
    model,_=fixture();met={m['id']:SimpleNamespace(**m) for m in model['metabolites']}
    class Met:
        def __init__(self,data):self.id=data['id'];self.name=data['name'];self.compartment=data['compartment']
    met={m['id']:Met(m) for m in model['metabolites']}
    obj=SimpleNamespace(metabolites=list(met.values()),reactions=[SimpleNamespace(id=r['id'],metabolites={met[m]:c for m,c in r['metabolites'].items()}) for r in model['reactions']])
    lookup={'r1':['P1'],'r2':['P2']}.get
    pd.testing.assert_frame_equal(build_structural_membership(model,model,lookup),build_structural_membership(obj,obj,lookup))


def test_versioned_export_preserves_legacy_files_and_missing_scores(tmp_path):
    model,pairs=fixture();pairs.loc[1,'SCC_adj']=float('nan');pairs.loc[1,'passes']=False
    membership=build_structural_membership(model,model,{'r1':['P1'],'r2':['P2']}.get)
    annotated,classes=annotate_metabolite_selection(pairs,membership)
    old=tmp_path/'mcdpfa_full_t.csv';old.write_text('legacy\n')
    folder=export_selection_tables(annotated,classes,membership,tmp_path,'t')
    assert old.read_text()=='legacy\n' and str(folder).endswith(SELECTION_VERSION)
    new=pd.read_csv(tmp_path/SELECTION_VERSION/'mcdpfa_full_t.csv')
    assert pd.isna(new.loc[1,'SCC_adj']) and new.selection_version.eq(SELECTION_VERSION).all()


def test_heatmap_counts_distinct_displayed_groups_and_keeps_strongest_passing_score():
    pairs = pd.DataFrame({
        "metabolite_id": ["two", "two", "two", "two", "two", "one", "one", "one", "one", "switched", "switched"],
        "Pathway Group": ["P1", "P1", "P1", "P2", "P3", "P1", "P1", "P2", "outside", "P1", "P2"],
        "SCC_adj": [0.4, -0.8, -0.9, 0.3, -0.67, 0.4, 0.6, 0.1, 0.8, 0.7, 0.7],
        "passes": [True, True, False, True, False, True, True, False, True, True, True],
        "pair_class": ["graded"] * 11,
        "metabolite_switch": [False] * 9 + [True, True],
    })
    membership = pairs[["metabolite_id", "Pathway Group"]].drop_duplicates().copy()
    membership["Reactions"] = ["R_" + group for group in membership["Pathway Group"]]
    (cells, order, _), = turnover_map_pages(pairs, ["P1", "P2", "P3"], structural_membership=membership)
    assert order == ["P1", "P2", "P3"]
    assert cells["metabolite_id"].tolist() == ["two", "two", "two"]
    cells = cells.set_index("Pathway Group")
    assert cells["SCC_adj"].to_dict() == {"P1": -0.8, "P2": 0.3, "P3": -0.67}
    assert cells["map_linking_evidence"].to_dict() == {"P1": True, "P2": True, "P3": False}


def test_linking_requires_unequal_sets_and_allows_partial_overlap():
    membership = pd.DataFrame({
        "metabolite_id": ["m_c"] * 4,
        "Pathway Group": ["A", "A", "B", "C"],
        "Reactions": ["R1", "R2", "R2;R1", "R1"],
    })
    pairs = pd.DataFrame({
        "metabolite_id": ["m_c"] * 3, "Pathway Group": ["A", "B", "C"],
        "SCC_adj": [0.4, 0.4, -0.5], "passes": [True] * 3,
        "pair_class": ["graded"] * 3, "metabolite_switch": [False] * 3,
    })
    _, same = annotate_metabolite_selection(pairs, membership, ["A", "B"])
    assert same.loc[0, "n_selected_pathways"] == 2
    assert same.loc[0, "n_distinct_reaction_sets"] == 1
    assert not same.loc[0, "linking"]
    _, overlapping = annotate_metabolite_selection(pairs, membership, ["A", "B", "C"])
    assert overlapping.loc[0, "n_distinct_reaction_sets"] == 2
    assert overlapping.loc[0, "linking"]

    (cells, _, _), = turnover_map_pages(pairs, ["A", "B"], structural_membership=membership)
    assert cells.empty
    (cells, _, _), = turnover_map_pages(pairs, ["A", "B", "C"], structural_membership=membership)
    assert set(cells["Pathway Group"]) == {"A", "B", "C"}
    (cells, _, _), = turnover_map_pages(
        pairs, ["A", "B", "C"], structural_membership=membership, min_pathway_coverage=3,
    )
    assert cells.empty


def test_identical_rounded_profiles_merge_across_all_visible_pathways():
    values = pd.DataFrame({
        "first": [0.5, 0.4, None],
        "second": [0.501, 0.4, None],
        "third": [0.5, 0.399, None],
        "different_value": [0.5, 0.41, None],
        "different_coverage": [0.5, 0.4, 0.0],
    }, index=["P1", "P2", "P3"])
    evidence = values.notna()
    evidence.loc["P2", "second"] = False
    labels = {"first": "A", "second": "B", "third": "C"}
    merged = merge_identical_metabolites(values, tolerance=2, labels=labels, evidence=evidence)
    assert set(merged) == {"A, B, C", "different_value", "different_coverage"}
    pd.testing.assert_series_equal(merged["A, B, C"], values["first"].rename("A, B, C"))
    assert ("P1", "A, B, C") in merged.attrs["linking_evidence"]
    assert ("P2", "A, B, C") not in merged.attrs["linking_evidence"]
    assert merged.attrs["partial_linking_evidence"] == {("P2", "A, B, C")}


def test_candidate_heatmap_preserves_linking_boundary_and_shared_support():
    from matplotlib import pyplot as plt
    from dpfa.mcdpfa.plots import draw_linking_heatmap

    values = pd.DataFrame({
        "triose": [-0.5, None], "interface": [0.5, 0.4],
        "local_a": [0.5, 0.4], "local_b": [0.501, 0.4],
    }, index=["P1", "P2"])
    values.attrs["column_blocks"] = {"triose": 0, "interface": 0, "local_a": 1, "local_b": 1}
    values.attrs["annotation_suffixes"] = {("P1", "local_a"): "‡", ("P1", "local_b"): "‡"}
    evidence = values.notna()
    evidence.loc["P2", "local_b"] = False
    merged = merge_identical_metabolites(values, tolerance=2, evidence=evidence)
    assert list(merged) == ["interface", "triose", "local_a, local_b"]
    assert merged.attrs["partial_linking_evidence"] == {("P2", "local_a, local_b")}
    fig, ax = plt.subplots()
    try:
        draw_linking_heatmap(ax, merged, "SCC", ".2f")
        assert len(ax.lines) == 1
        assert list(ax.lines[0].get_xdata()) == [2, 2]
        assert len(ax.patches) == 4
        assert {"Linking", "Other candidates"} <= {label.get_text() for label in ax.texts}
        assert len([label for label in ax.texts if label.get_text() == "0.50‡"]) == 1
        assert "Shared DRF support" in ax.get_xlabel()
    finally:
        plt.close(fig)


def test_noninformative_structural_difference_does_not_count_as_linking_evidence():
    pairs = pd.DataFrame({
        "metabolite_id": ["icit_c"] * 3, "Pathway Group": ["TCA", "Glyoxylate", "Other"],
        "SCC_adj": [0.5, 0.5, 0.5], "passes": [True] * 3,
        "pair_class": ["graded"] * 3, "metabolite_switch": [False] * 3,
    })
    membership = pairs[["metabolite_id", "Pathway Group"]].assign(Reactions=["ACONTb", "ACONTb;ICL", "ICL"])
    (cells, _, _), = turnover_map_pages(
        pairs, structural_membership=membership, informative_reactions={"ACONTb"},
    )
    assert cells.empty

    (cells, _, _), = turnover_map_pages(
        pairs, structural_membership=membership, informative_reactions={"ACONTb", "ICL"},
    )
    assert set(cells["Pathway Group"]) == {"TCA", "Glyoxylate", "Other"}


def test_linking_requires_two_passing_groups_with_different_informative_reactions():
    pairs = pd.DataFrame({"metabolite_id": ["m"] * 3, "Pathway Group": ["A", "B", "C"],
                          "pair_class": ["graded"] * 3, "passes": [True, True, False]})
    membership = pairs[["metabolite_id", "Pathway Group"]].assign(Reactions=["r1", "r1;r2", "r3"])

    def counts(informative, minimum=2):
        _, classes = annotate_metabolite_selection(
            pairs, membership, min_linking_pathways=minimum, informative_reactions=informative)
        return classes.iloc[0]

    assert counts({"r1", "r3"}).candidate
    assert not counts({"r1", "r3"}).linking
    assert not counts({"r2", "r3"}).linking
    assert counts({"r1", "r2"}).linking
    assert not counts({"r1", "r2", "r3"}, 3).linking
    pairs.loc[2, "passes"] = True
    assert counts({"r1", "r2", "r3"}, 3).linking
