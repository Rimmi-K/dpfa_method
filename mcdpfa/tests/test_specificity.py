"""Check metabolite specificity using lightweight model fixtures."""

import matplotlib
matplotlib.use("Agg")  # headless backend -- the canary test below drives
                        # analyze_mets_turnover(), which may call into
                        # mcdpfa.plots' matplotlib.pyplot; must be set before
                        # that import happens anywhere in this process.

import pytest
from scipy.stats import hypergeom

from dpfa.mcdpfa.core import analyze_mets_turnover, SELECTION_VERSION
from dpfa.mcdpfa.specificity import (
    apply_metabolite_weights,
    build_background_reaction_set,
    compute_legacy_metabolite_weights,
    compute_metabolite_specificity_weights,
    compute_pair_drf_fractions,
    get_metabolite_weights,
)
from dpfa.utils.specificity import specificity_weight
from dpfa.utils.turnover import DEFAULT_SENTINEL


# ---------------------------------------------------------------------------
# Model fixtures
# ---------------------------------------------------------------------------

class FakeMetabolite:
    def __init__(self, met_id):
        self.id = met_id
        self.name = met_id
        self.reactions = set()  # filled in by FakeReaction.__init__


class FakeReaction:
    def __init__(self, rxn_id, metabolites):
        self.id = rxn_id
        self.metabolites = {m: 1.0 for m in metabolites}
        for m in metabolites:
            m.reactions.add(self)


class FakeSolution:
    def __init__(self, fluxes):
        self.fluxes = fluxes


class FakeModel:
    def __init__(self, reactions, metabolites, fluxes=None):
        self.reactions = reactions
        self.metabolites = metabolites
        self._fluxes = fluxes or {}

    def optimize(self):
        return FakeSolution(self._fluxes)


class FakePathwayDB:
    def __init__(self, reaction_to_pathways):
        self._map = reaction_to_pathways

    def get_pathways_for_reaction(self, rxn_id):
        return self._map.get(rxn_id, [])


def _drf_df(significant_ids, all_ids):
    import pandas as pd

    return pd.DataFrame({
        "reaction_id": list(all_ids),
        "DRF_category": [
            "Major Increased" if rid in significant_ids else "Unchanged" for rid in all_ids
        ],
    })


def _build_specificity_fixture():
    """
    7 background reactions (R_A..R_G), 2 flagged DRF-significant (R_A, R_B).
    MET_SPECIFIC touches only R_A/R_B (A_i=2, a_i=2 -- highly specific to the
    DRF set). MET_NONSPECIFIC touches all 7 (A_i=M=7, a_i=2 -- touches the
    entire background, minimally specific). Same model used for both control
    and experimental (specificity weights don't depend on flux values, only
    on model structure + drf_df) unless a caller wants distinct flux dicts.
    """
    met_specific = FakeMetabolite("met_specific_c")
    met_nonspecific = FakeMetabolite("met_nonspecific_c")

    r_a = FakeReaction("R_A", [met_specific, met_nonspecific])
    r_b = FakeReaction("R_B", [met_specific, met_nonspecific])
    r_c = FakeReaction("R_C", [met_nonspecific])
    r_d = FakeReaction("R_D", [met_nonspecific])
    r_e = FakeReaction("R_E", [met_nonspecific])
    r_f = FakeReaction("R_F", [met_nonspecific])
    r_g = FakeReaction("R_G", [met_nonspecific])

    reactions = [r_a, r_b, r_c, r_d, r_e, r_f, r_g]
    metabolites = [met_specific, met_nonspecific]
    all_ids = [r.id for r in reactions]
    drf_df = _drf_df(significant_ids={"R_A", "R_B"}, all_ids=all_ids)

    return reactions, metabolites, drf_df, met_specific.id, met_nonspecific.id


# ---------------------------------------------------------------------------
# build_background_reaction_set / compute_metabolite_specificity_weights
# ---------------------------------------------------------------------------

def test_build_background_reaction_set_unions_both_models():
    reactions, metabolites, _drf, _spec_id, _nonspec_id = _build_specificity_fixture()
    model_a = FakeModel(reactions[:5], metabolites)
    model_b = FakeModel(reactions[3:], metabolites)  # overlaps + adds new ones
    background = build_background_reaction_set(model_a, model_b)
    assert background == {r.id for r in reactions}


def test_compute_metabolite_specificity_weights_matches_shared_utility_directly():
    reactions, metabolites, drf_df, spec_id, nonspec_id = _build_specificity_fixture()
    model = FakeModel(reactions, metabolites)

    weights = compute_metabolite_specificity_weights(model, model, drf_df)

    # M=7 (all reactions), S=2 (R_A, R_B). MET_SPECIFIC: A_i=2, a_i=2.
    # MET_NONSPECIFIC: A_i=7, a_i=2. Recomputed here independently via the
    # shared utility (not hardcoded), so this checks compute_metabolite_
    # specificity_weights derives M/S/A_i/a_i correctly from the model/drf_df,
    # not that the underlying math is right (utils/tests/test_specificity.py
    # already covers that).
    _, expected_specific = specificity_weight(a_i=2, A_i=2, S=2, M=7)
    _, expected_nonspecific = specificity_weight(a_i=2, A_i=7, S=2, M=7)

    assert weights[spec_id] == pytest.approx(expected_specific)
    assert weights[nonspec_id] == pytest.approx(expected_nonspecific)


def test_compute_metabolite_specificity_weights_specific_metabolite_weighted_higher():
    reactions, metabolites, drf_df, spec_id, nonspec_id = _build_specificity_fixture()
    model = FakeModel(reactions, metabolites)
    weights = compute_metabolite_specificity_weights(model, model, drf_df)
    assert weights[spec_id] > weights[nonspec_id]


# ---------------------------------------------------------------------------
# compute_legacy_metabolite_weights
# ---------------------------------------------------------------------------

def test_compute_legacy_metabolite_weights_binary_by_currency_list():
    atp = FakeMetabolite("atp_c")  # base id "atp" is in DEFAULT_CURRENCY_METABOLITES
    glucose = FakeMetabolite("glc__D_c")  # not a currency metabolite
    r1 = FakeReaction("R1", [atp, glucose])
    model = FakeModel([r1], [atp, glucose])

    weights = compute_legacy_metabolite_weights(model, model)
    assert weights["atp_c"] == 0.0
    assert weights["glc__D_c"] == 1.0


# ---------------------------------------------------------------------------
# get_metabolite_weights dispatch
# ---------------------------------------------------------------------------

def test_get_metabolite_weights_none_mode_returns_none():
    reactions, metabolites, drf_df, _s, _n = _build_specificity_fixture()
    model = FakeModel(reactions, metabolites)
    assert get_metabolite_weights("none", model, model, drf_df) is None


def test_get_metabolite_weights_specificity_requires_drf_df():
    reactions, metabolites, _drf, _s, _n = _build_specificity_fixture()
    model = FakeModel(reactions, metabolites)
    with pytest.raises(ValueError):
        get_metabolite_weights("specificity", model, model, drf_df=None)


def test_get_metabolite_weights_unknown_mode_raises():
    reactions, metabolites, drf_df, _s, _n = _build_specificity_fixture()
    model = FakeModel(reactions, metabolites)
    with pytest.raises(ValueError):
        get_metabolite_weights("bogus_mode", model, model, drf_df)


# ---------------------------------------------------------------------------
# apply_metabolite_weights -- output-side multiplication, sentinel exclusion
# ---------------------------------------------------------------------------

def test_apply_metabolite_weights_multiplies_non_sentinel_entries():
    log2fc_map = {("met1", "P1"): 2.0, ("met2", "P1"): -1.0}
    weights = {"met1": 0.25, "met2": 0.5}
    out = apply_metabolite_weights(log2fc_map, weights)
    assert out[("met1", "P1")] == pytest.approx(0.5)
    assert out[("met2", "P1")] == pytest.approx(-0.5)


def test_apply_metabolite_weights_passes_sentinel_rows_through_unchanged():
    log2fc_map = {
        ("met_sentinel_pos", "P1"): DEFAULT_SENTINEL,
        ("met_sentinel_neg", "P1"): -DEFAULT_SENTINEL,
        ("met_real", "P1"): 2.0,
    }
    # Even a near-zero weight must NOT touch the sentinel rows.
    weights = {"met_sentinel_pos": 0.01, "met_sentinel_neg": 0.01, "met_real": 0.01}
    out = apply_metabolite_weights(log2fc_map, weights)
    assert out[("met_sentinel_pos", "P1")] == DEFAULT_SENTINEL
    assert out[("met_sentinel_neg", "P1")] == -DEFAULT_SENTINEL
    assert out[("met_real", "P1")] == pytest.approx(0.02)


def test_apply_metabolite_weights_defaults_missing_metabolite_to_weight_one():
    log2fc_map = {("met_unknown", "P1"): 3.0}
    out = apply_metabolite_weights(log2fc_map, weights={})
    assert out[("met_unknown", "P1")] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# Canary test: end-to-end through analyze_mets_turnover, output-side
# multiplication vs. the input-side no-op the review caught.
# ---------------------------------------------------------------------------

def test_analyze_mets_turnover_specificity_weighting_changes_output_nontrivially(tmp_path):
    """
    Two metabolites with substantially different w_i (met_specific, highly
    specific to the DRF set; met_nonspecific, touching the whole background)
    must end up with DIFFERENT, non-trivial log2FC_fluxsum shifts between
    metabolite_weighting="specificity" and "none" -- this is the test that
    would have failed against the original (input-side, self-cancelling)
    design, since multiplying both flux_experimental and flux_control by the
    same w_i before the ratio cancels out identically.

    Both metabolites' turnover uses genuine ratios (both sides comfortably
    above min_flux), not sentinel rows -- a sentinel-row fixture would pass
    this test vacuously since sentinel rows are deliberately excluded from
    weighting (see test_analyze_mets_turnover_sentinel_rows_are_unaffected_by_weighting).
    """
    reactions, metabolites, drf_df, spec_id, nonspec_id = _build_specificity_fixture()
    pathway_db = FakePathwayDB({r.id: ["P1"] for r in reactions})

    control_fluxes = {"R_A": 1.0, "R_B": 1.0, "R_C": 1.0, "R_D": 1.0, "R_E": 1.0, "R_F": 1.0, "R_G": 1.0}
    experimental_fluxes = {"R_A": 2.0, "R_B": 2.0, "R_C": 1.0, "R_D": 1.0, "R_E": 1.0, "R_F": 1.0, "R_G": 1.0}
    model_control = FakeModel(reactions, metabolites, fluxes=control_fluxes)
    model_experimental = FakeModel(reactions, metabolites, fluxes=experimental_fluxes)

    common_kwargs = dict(
        model=model_control,
        model_experimental=model_experimental,
        model_control=model_control,
        pathway_db=pathway_db,
        tissue="test_tissue",
        exclude_subsystems=(),
        merge_compartments=True,
    )

    df_none, _rxns_exp_none, _rxns_ctrl_none = analyze_mets_turnover(
        output_dir=str(tmp_path / "none"),
        metabolite_weighting="none",
        **common_kwargs,
    )
    df_specificity, _rxns_exp_spec, _rxns_ctrl_spec = analyze_mets_turnover(
        output_dir=str(tmp_path / "specificity"),
        metabolite_weighting="specificity",
        drf_df=drf_df,
        **common_kwargs,
    )

    raw = df_none.set_index("metabolite_id")["log2FC_fluxsum"]
    weighted = df_specificity.set_index("metabolite_id")["log2FC_fluxsum"]

    shift_specific = abs(raw[spec_id] - weighted[spec_id])
    shift_nonspecific = abs(raw[nonspec_id] - weighted[nonspec_id])

    # Both must actually move (weighting isn't a no-op)...
    assert shift_specific > 1e-9
    assert shift_nonspecific > 1e-9
    # ...and by DIFFERENT amounts (the two metabolites' distinct w_i must
    # produce distinct rescalings, not the same global fudge factor).
    assert shift_specific != pytest.approx(shift_nonspecific, rel=1e-6)


def test_analyze_mets_turnover_sentinel_rows_are_unaffected_by_weighting(tmp_path):
    """A metabolite whose turnover produces a sentinel row (one-sided
    appearance: zero flux in control, nonzero in experimental) must get the
    exact same log2FC_fluxsum in "specificity" and "none" modes."""
    met_appear = FakeMetabolite("met_appear_c")
    r1 = FakeReaction("R1", [met_appear])
    reactions = [r1]
    metabolites = [met_appear]
    pathway_db = FakePathwayDB({"R1": ["P1"]})
    drf_df = _drf_df(significant_ids={"R1"}, all_ids=["R1"])

    model_control = FakeModel(reactions, metabolites, fluxes={"R1": 0.0})
    model_experimental = FakeModel(reactions, metabolites, fluxes={"R1": 5.0})

    common_kwargs = dict(
        model=model_control,
        model_experimental=model_experimental,
        model_control=model_control,
        pathway_db=pathway_db,
        tissue="test_tissue",
        exclude_subsystems=(),
        merge_compartments=True,
        min_flux=1e-3,
    )

    df_none, _rxns_exp_none, _rxns_ctrl_none = analyze_mets_turnover(
        output_dir=str(tmp_path / "none"), metabolite_weighting="none", **common_kwargs
    )
    df_specificity, _rxns_exp_spec, _rxns_ctrl_spec = analyze_mets_turnover(
        output_dir=str(tmp_path / "specificity"),
        metabolite_weighting="specificity",
        drf_df=drf_df,
        **common_kwargs,
    )

    raw_value = df_none.set_index("metabolite_id")["log2FC_fluxsum"]["met_appear_c"]
    weighted_value = df_specificity.set_index("metabolite_id")["log2FC_fluxsum"]["met_appear_c"]
    assert raw_value == pytest.approx(DEFAULT_SENTINEL)
    assert weighted_value == pytest.approx(DEFAULT_SENTINEL)


# ---------------------------------------------------------------------------
# f_glob and the SCC_adj selection (decision 2026-10-05)
# ---------------------------------------------------------------------------

def test_compute_pair_drf_fractions_counts_informative_drf_only():
    reactions, metabolites, _drf, spec_id, nonspec_id = _build_specificity_fixture()
    model = FakeModel(reactions, metabolites)
    import pandas as pd
    drf_df = pd.DataFrame({
        "reaction_id": [r.id for r in reactions],
        # R_A informative; R_B On and R_C Off are NOT informative; the rest Expected/Unchanged
        "DRF_category": ["Major Increased", "On", "Off", "Expected Decreased", "Unchanged",
                         "Minor Decreased", "Reversed"],
    })
    pathway_db = FakePathwayDB({"R_A": ["P1"], "R_B": ["P1"], "R_C": ["P1"], "R_D": ["P2"],
                                "R_E": ["P2"], "R_F": ["P2"], "R_G": ["P2"]})
    frac = compute_pair_drf_fractions(model, model, drf_df, pathway_db.get_pathways_for_reaction)

    # met_specific: R_A, R_B (A_m = 2), both in P1, only R_A informative
    assert frac[(spec_id, "P1")] == {"a_mP": 1, "A_mP": 2, "A_m": 2, "f_glob": 0.5, "f_in": 0.5}
    # met_nonspecific: all 7 reactions; P1 has R_A,R_B,R_C (1 informative), P2 has R_D..R_G (R_F, R_G)
    assert frac[(nonspec_id, "P1")]["f_glob"] == pytest.approx(1 / 7)
    assert frac[(nonspec_id, "P2")] == {"a_mP": 2, "A_mP": 4, "A_m": 7, "f_glob": pytest.approx(2 / 7), "f_in": 0.5}


def test_analyze_mets_turnover_scc_adj_selects_the_metabolite_that_deviates_from_the_background(tmp_path):
    """
    Hub H takes part in six background reactions (all double: r~ = 2, DRF 'Expected') and in the
    one reaction of pathway P7 that stays put ('Minor': it changed LESS than the
    background). Its SCC_adj is 0 in the background pathways and (1 - 2)/(1 + 2) = -1/3 in P7,
    but f_glob = 1/7 there; M is touched only by that reaction (f_glob = 1). With a strict
    f_glob_min only M is a candidate; R_ON contributes to its full turnover.
    """
    import pandas as pd
    hub, m = FakeMetabolite("hub_c"), FakeMetabolite("m_c")
    bg = [FakeReaction(f"R{i}", [hub]) for i in range(1, 7)]
    r7 = FakeReaction("R7", [hub, m])
    r_on = FakeReaction("R_ON", [m])
    reactions, metabolites = bg + [r7, r_on], [hub, m]
    pathway_db = FakePathwayDB({**{f"R{i}": [f"P{i}"] for i in range(1, 7)}, "R7": ["P7"], "R_ON": ["P7"]})
    control = {**{f"R{i}": 1.0 for i in range(1, 7)}, "R7": 1.0, "R_ON": 0.0}
    experimental = {**{f"R{i}": 2.0 for i in range(1, 7)}, "R7": 1.0, "R_ON": 5.0}
    drf_df = pd.DataFrame({
        "reaction_id": [r.id for r in reactions],
        "DRF_category": ["Expected Increased"] * 6 + ["Minor Increased", "On"],
    })
    kwargs = dict(
        model=FakeModel(reactions, metabolites, fluxes=control),
        model_experimental=FakeModel(reactions, metabolites, fluxes=experimental),
        model_control=FakeModel(reactions, metabolites, fluxes=control),
        pathway_db=pathway_db, tissue="t", exclude_subsystems=(), metabolite_weighting="none", drf_df=drf_df,
    )
    df, _, _ = analyze_mets_turnover(output_dir=str(tmp_path / "strict"), f_glob_min=0.5, **kwargs)
    row = df.set_index(["metabolite_id", "Metabolic Pathways"])

    assert df.r_tilde.iloc[0] == pytest.approx(2.0)
    assert row.loc[("hub_c", "P1"), "SCC_adj"] == pytest.approx(0.0)
    assert row.loc[("hub_c", "P7"), "SCC_adj"] == pytest.approx(-1 / 3)
    assert row.loc[("hub_c", "P7"), "f_glob"] == pytest.approx(1 / 7)
    # Full turnover includes R_ON; the background median stays at 2.
    assert row.loc[("m_c", "P7"), "T_experimental"] == pytest.approx(6.0)
    assert row.loc[("m_c", "P7"), "SCC_adj"] == pytest.approx(0.5)
    assert row.loc[("m_c", "P7"), "f_glob"] == pytest.approx(0.5)       # a = 1 (R7), A_m = 2
    assert bool(row.loc[("m_c", "P7"), "passes"]) is True
    assert bool(row.loc[("hub_c", "P7"), "passes"]) is False            # f_glob 1/7 < 0.5
    assert set(df.loc[df.candidate_metabolite, "metabolite_id"]) == {"m_c"}
    assert not df.selected_metabolite.any()  # M is Candidate in only one structural pathway

    # The hub passes only in P7, even with a lenient f_glob_min.
    tables = []
    df2, _, _ = analyze_mets_turnover(output_dir=str(tmp_path / "lenient"), f_glob_min=0.1,
                                     heatmap_tables=tables, **kwargs)
    assert set(df2.loc[df2.candidate_metabolite, "metabolite_id"]) == {"hub_c", "m_c"}
    assert not df2.linking_metabolite.any()
    assert not df2.selected_metabolite.any()
    assert int(df2[(df2.metabolite_id == "hub_c") & df2.passes].shape[0]) == 1
    assert not df2.displayed_linking_metabolite.any()
    assert df2.map_role.eq("").all()
    assert len(tables) == 1 and tables[0].empty
    assert (tmp_path / "lenient" / SELECTION_VERSION / "plots" / "mcPFA_heatmap_t.png").is_file()


def test_heatmap_roles_main_and_extra_pathways(tmp_path):
    """
    Background: six pathways double (r~ = 2). Metabolite X deviates in the significant pathway
    P_SIG (-1/3) and strongly in the non-significant P_OTHER (-3/5); Y deviates only in P_OTHER.
    P_SIG and P_LINK share the same reaction. The extra P_OTHER supplies a different
    reaction set for X only when extension is enabled and its threshold is met.
    """
    import pandas as pd
    bg = FakeMetabolite("bg_c")
    x, y = FakeMetabolite("x_c"), FakeMetabolite("y_c")
    bgr = [FakeReaction(f"R{i}", [bg]) for i in range(1, 7)]
    r_sig, r_ox, r_oy = FakeReaction("R_SIG", [x]), FakeReaction("R_OX", [x]), FakeReaction("R_OY", [y])
    reactions, metabolites = bgr + [r_sig, r_ox, r_oy], [bg, x, y]
    pathway_db = FakePathwayDB({**{f"R{i}": [f"B{i}"] for i in range(1, 7)},
                                "R_SIG": ["P_SIG", "P_LINK"], "R_OX": ["P_OTHER"], "R_OY": ["P_OTHER"]})
    control = {**{f"R{i}": 1.0 for i in range(1, 7)}, "R_SIG": 1.0, "R_OX": 2.0, "R_OY": 2.0}
    experimental = {**{f"R{i}": 2.0 for i in range(1, 7)}, "R_SIG": 1.0, "R_OX": 1.0, "R_OY": 1.0}
    drf_df = pd.DataFrame({"reaction_id": [r.id for r in reactions],
                           "DRF_category": ["Expected Increased"] * 6 + ["Minor Increased"] + ["Major Decreased"] * 2})
    kwargs = dict(
        model=FakeModel(reactions, metabolites, fluxes=control),
        model_experimental=FakeModel(reactions, metabolites, fluxes=experimental),
        model_control=FakeModel(reactions, metabolites, fluxes=control),
        pathway_db=pathway_db, tissue="t", exclude_subsystems=(), metabolite_weighting="none", drf_df=drf_df,
        pathways_filter=["P_SIG", "P_LINK"],
    )
    df, _, _ = analyze_mets_turnover(output_dir=str(tmp_path / "ext"), extend_pathways=True, **kwargs)
    role = df.set_index(["metabolite_id", "Metabolic Pathways"]).map_role
    assert role[("x_c", "P_SIG")] == "main"
    assert role[("x_c", "P_OTHER")] == "extra"          # |SCC_adj| = 0.6 >= 0.3
    assert role[("y_c", "P_OTHER")] == ""               # passes, but y is not a core metabolite
    assert set(df.loc[df.displayed_linking_metabolite, "metabolite_id"]) == {"x_c"}
    assert not df.selected_metabolite.any()

    strict, _, _ = analyze_mets_turnover(output_dir=str(tmp_path / "strict"), extend_pathways=True,
                                         extend_scc_threshold=0.7, **kwargs)
    assert strict.map_role.eq("").all()
    off, _, _ = analyze_mets_turnover(output_dir=str(tmp_path / "off"), **kwargs)
    assert off.map_role.eq("").all()

    narrow, _, _ = analyze_mets_turnover(
        output_dir=str(tmp_path / "narrow"), extend_pathways=True, **{**kwargs, "pathways_filter": ["P_SIG"]},
    )
    assert set(narrow.loc[narrow.displayed_linking_metabolite, "metabolite_id"]) == {"x_c"}
    assert set(narrow.loc[narrow.map_role.ne(""), "Pathway Group"]) == {"P_SIG", "P_OTHER", "P_LINK"}
    assert not narrow.selected_metabolite.any()

    covered, _, _ = analyze_mets_turnover(
        output_dir=str(tmp_path / "covered"), extend_pathways=True, excluded_display_pathways=["P_OTHER"],
        **{**kwargs, "pathways_filter": ["P_SIG"]},
    )
    assert covered.map_role.eq("").all()
    assert covered.loc[covered["Pathway Group"].eq("P_OTHER"), "passes"].any()


def test_heatmap_requires_two_significant_pathways_on_each_page(tmp_path):
    """Split pages keep a standalone PNG each, with no eligible columns on either page."""
    import os
    import pandas as pd
    bg, x = FakeMetabolite("bg_c"), FakeMetabolite("x_c")
    bgr = [FakeReaction(f"R{i}", [bg]) for i in range(1, 7)]
    r1, r2 = FakeReaction("R_S1", [x]), FakeReaction("R_S2", [x])
    reactions, metabolites = bgr + [r1, r2], [bg, x]
    pathway_db = FakePathwayDB({**{f"R{i}": [f"B{i}"] for i in range(1, 7)}, "R_S1": ["P_S1"], "R_S2": ["P_S2"]})
    control = {**{f"R{i}": 1.0 for i in range(1, 7)}, "R_S1": 1.0, "R_S2": 2.0}
    experimental = {**{f"R{i}": 2.0 for i in range(1, 7)}, "R_S1": 1.0, "R_S2": 1.0}
    drf_df = pd.DataFrame({"reaction_id": [r.id for r in reactions],
                           "DRF_category": ["Expected Increased"] * 6 + ["Minor Increased", "Counter Decreased"]})
    kwargs = dict(
        model=FakeModel(reactions, metabolites, fluxes=control),
        model_experimental=FakeModel(reactions, metabolites, fluxes=experimental),
        model_control=FakeModel(reactions, metabolites, fluxes=control),
        pathway_db=pathway_db, tissue="t", exclude_subsystems=(), metabolite_weighting="none", drf_df=drf_df,
        pathways_filter=["P_S1", "P_S2"], min_pathway_coverage=1,
    )
    paged_tables, single_tables = [], []
    paged, _, _ = analyze_mets_turnover(
        output_dir=str(tmp_path / "paged"), pathway_pages=[["P_S1"], ["P_S2"]], heatmap_tables=paged_tables, **kwargs,
    )
    single, _, _ = analyze_mets_turnover(output_dir=str(tmp_path / "single"), heatmap_tables=single_tables, **kwargs)
    assert sorted(os.listdir(tmp_path / "paged" / SELECTION_VERSION / "plots")) == ["mcPFA_heatmap_t.png", "mcPFA_heatmap_t_page2.png"]
    assert sorted(os.listdir(tmp_path / "single" / SELECTION_VERSION / "plots")) == ["mcPFA_heatmap_t.png"]
    assert [table.index.tolist() for table in paged_tables] == [[], []]
    assert all(table.empty for table in paged_tables)
    assert len(single_tables) == 1 and single_tables[0].notna().sum().tolist() == [2]
    assert paged.map_role.eq("").all()
    assert single.loc[single.map_role.eq("main"), "Pathway Group"].tolist() == ["P_S1", "P_S2"]
    assert not paged.map_linking_evidence.any()
    assert set(single.loc[single.map_linking_evidence, "Pathway Group"]) == {"P_S1", "P_S2"}
    display_columns = ["map_role", "displayed_linking_metabolite", "map_linking_evidence"]
    pd.testing.assert_frame_equal(paged.drop(columns=display_columns), single.drop(columns=display_columns))
    passing = paged[paged.passes].set_index("Metabolic Pathways")
    assert set(passing.index) == {"P_S1", "P_S2"}
    assert (passing.pair_class == "graded").all()
