"""Check turnover calculations and numerical thresholds."""

import pytest

from dpfa.utils.turnover import (
    compute_metabolite_turnover,
    compute_metabolite_turnover_by_kegg_pathway,
    compute_metabolite_turnover_by_subsystem,
    continuous_turnover,
    log2fc_from_turnover,
    scc_adj_from_turnover,
)


# --------------------------------------------------------------------------
# log2fc_from_turnover
# --------------------------------------------------------------------------

def test_log2fc_real_ratio_when_both_sides_above_min_flux():
    result = log2fc_from_turnover({"k": 4.0}, {"k": 1.0}, min_flux=1e-5)
    assert result["k"] == pytest.approx(2.0)  # log2(4/1) = 2


def test_log2fc_sentinel_when_one_side_below_min_flux():
    result = log2fc_from_turnover({"k": 1.0}, {"k": 0.0}, min_flux=1e-3, sentinel=6.0)
    assert result["k"] == pytest.approx(6.0)

    result_rev = log2fc_from_turnover({"k": 0.0}, {"k": 1.0}, min_flux=1e-3, sentinel=6.0)
    assert result_rev["k"] == pytest.approx(-6.0)


def test_log2fc_dropped_when_both_sides_below_min_flux():
    result = log2fc_from_turnover({"k": 1e-6}, {"k": 1e-6}, min_flux=1e-3)
    assert "k" not in result


def test_log2fc_covers_union_of_keys():
    result = log2fc_from_turnover({"a": 1.0}, {"b": 1.0}, min_flux=1e-5)
    assert set(result) == {"a", "b"}
    assert result["a"] == pytest.approx(6.0)   # a: exp=1, ctrl=0 -> sentinel
    assert result["b"] == pytest.approx(-6.0)  # b: exp=0, ctrl=1 -> -sentinel


# --------------------------------------------------------------------------
# compute_metabolite_turnover + the two vocabulary-specific wrappers
# --------------------------------------------------------------------------

class FakeMetabolite:
    def __init__(self, met_id):
        self.id = met_id
        self.reactions = set()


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
    def __init__(self, reactions, metabolites, fluxes):
        self.reactions = reactions
        self.metabolites = metabolites
        self._fluxes = fluxes

    def optimize(self):
        return FakeSolution(self._fluxes)


def _build_model():
    m1 = FakeMetabolite("m1")
    m2 = FakeMetabolite("m2")
    r1 = FakeReaction("R1", [m1])          # subsystem: P1 ; kegg: Q1
    r2 = FakeReaction("R2", [m1, m2])      # subsystem: P1, P2 ; kegg: Q1
    r3 = FakeReaction("R3", [m2])          # subsystem: P2 (kegg: none)
    model = FakeModel(
        reactions=[r1, r2, r3],
        metabolites=[m1, m2],
        fluxes={"R1": 2.0, "R2": 3.0, "R3": 0.0},
    )
    return model


def test_compute_metabolite_turnover_sums_abs_flux_per_met_pathway():
    model = _build_model()
    reaction_to_pathways = {"R1": ["P1"], "R2": ["P1", "P2"], "R3": ["P2"]}
    flux_sum = compute_metabolite_turnover(model, reaction_to_pathways.get)

    assert flux_sum[("m1", "P1")] == pytest.approx(2.0 + 3.0)  # R1 + R2 both touch m1, both tagged P1
    assert flux_sum[("m1", "P2")] == pytest.approx(3.0)        # R2 touches m1 and is also tagged P2
    assert flux_sum[("m2", "P1")] == pytest.approx(3.0)        # only R2 touches m2 and is tagged P1
    assert flux_sum[("m2", "P2")] == pytest.approx(3.0)        # R2 (m2, P2) -- R3 contributes 0 flux, dropped
    # R3 has zero flux -> contributes nothing, not even a zero entry
    assert len(flux_sum) == 4


def test_compute_metabolite_turnover_excludes_pathways():
    model = _build_model()
    reaction_to_pathways = {"R1": ["P1"], "R2": ["P1", "P2"], "R3": ["P2"]}
    flux_sum = compute_metabolite_turnover(model, reaction_to_pathways.get, excluded_pathways={"P2"})
    assert all(pathway != "P2" for _, pathway in flux_sum)


def test_compute_metabolite_turnover_return_rxns():
    model = _build_model()
    reaction_to_pathways = {"R1": ["P1"], "R2": ["P1", "P2"], "R3": ["P2"]}
    flux_sum, rxn_details = compute_metabolite_turnover(
        model, reaction_to_pathways.get, return_rxns=True, store_contribs=True,
    )
    assert dict(rxn_details[("m1", "P1")]) == {"R1": pytest.approx(2.0), "R2": pytest.approx(3.0)}


def test_compute_metabolite_turnover_by_subsystem_matches_generic_core():
    """The mc-DPFA-vocabulary wrapper must delegate to compute_metabolite_turnover
    unchanged -- same numbers as calling the generic core directly with the same
    reaction->pathways lookup."""
    model = _build_model()

    class FakePathwayDB:
        _map = {"R1": ["P1"], "R2": ["P1", "P2"], "R3": ["P2"]}

        def get_pathways_for_reaction(self, rxn_id):
            return self._map.get(rxn_id, [])

    pathway_db = FakePathwayDB()
    via_wrapper = compute_metabolite_turnover_by_subsystem(model, pathway_db)
    via_generic = compute_metabolite_turnover(model, pathway_db.get_pathways_for_reaction)
    assert via_wrapper == via_generic


def test_compute_metabolite_turnover_by_kegg_pathway_matches_generic_core():
    model = _build_model()
    kegg_pathway_reactions = {"Q1": {"R1", "R2"}}  # inverted: pathway -> set(reaction_id)

    via_wrapper = compute_metabolite_turnover_by_kegg_pathway(model, kegg_pathway_reactions)
    assert via_wrapper[("m1", "Q1")] == pytest.approx(2.0 + 3.0)
    assert via_wrapper[("m2", "Q1")] == pytest.approx(3.0)
    assert all(pathway == "Q1" for _, pathway in via_wrapper)  # R3 untagged in kegg graph -> no P2/Q2 entries


# ---------------------------------------------------------------------------
# continuous_turnover / scc_adj_from_turnover (mc-DPFA's SCC_adj, 2026-10-05)
# ---------------------------------------------------------------------------

def test_continuous_turnover_drops_excluded_reactions_and_uses_stoichiometry():
    model = _build_model()
    model.reactions[1].metabolites = {m: 2.0 for m in model.reactions[1].metabolites}   # R2: |s| = 2
    details = {("m1", "P1"): [("R1", 2.0), ("R2", 3.0)], ("m2", "P2"): [("R2", 3.0)]}

    assert continuous_turnover(details, model) == {("m1", "P1"): 2.0 + 3.0 * 2.0, ("m2", "P2"): 6.0}
    assert continuous_turnover(details, model, use_stoichiometry=False) == {("m1", "P1"): 5.0, ("m2", "P2"): 3.0}
    # a pair made only of excluded (On/Off) reactions disappears
    assert continuous_turnover(details, model, exclude_reactions={"R2"}) == {("m1", "P1"): 2.0}


def test_scc_adj_is_zero_for_pairs_that_follow_the_global_scale():
    # three pairs halve (the growth background), one stays -> r~ = 0.5
    exp = {"a": 1.0, "b": 2.0, "c": 4.0, "d": 3.0}
    ctrl = {"a": 2.0, "b": 4.0, "c": 8.0, "d": 3.0}
    table, r_tilde = scc_adj_from_turnover(exp, ctrl, min_flux=1e-3)
    assert r_tilde == pytest.approx(0.5)
    for key in "abc":
        assert table[key]["scc_adj"] == pytest.approx(0.0)
        assert table[key]["pair_class"] == "graded"
    # unchanged turnover against a halved background = a 2x relative increase: (3 - 1.5) / (3 + 1.5)
    assert table["d"]["scc_adj"] == pytest.approx(1.0 / 3.0)


def test_scc_adj_pair_classes():
    exp = {"bg1": 1.0, "bg2": 1.0, "bg3": 1.0, "one": 1.0, "sub_bg": 0.0005, "sub_eff": 0.0005, "tiny": 1e-6}
    ctrl = {"bg1": 1.0, "bg2": 1.0, "bg3": 1.0, "one": 0.0, "sub_bg": 0.0012, "sub_eff": 5.0, "tiny": 1e-6}
    table, r_tilde = scc_adj_from_turnover(exp, ctrl, min_flux=1e-3, effect=0.2)
    assert r_tilde == pytest.approx(1.0)
    assert "tiny" not in table                                    # both sides below min_flux
    assert table["one"]["pair_class"] == "one_sided" and table["one"]["scc_adj"] == 1.0
    # floor: T_A' = max(0.0005, 0.001) = 0.001 vs T_B' = 0.0012 -> |SCC| = 0.09 < 0.2
    assert table["sub_bg"]["pair_class"] == "graded"
    assert table["sub_bg"]["scc_adj"] == pytest.approx((0.001 - 0.0012) / (0.001 + 0.0012))
    assert table["sub_eff"]["pair_class"] == "subfloor_effect"


def test_scc_adj_without_any_two_sided_pair_uses_r_tilde_one():
    table, r_tilde = scc_adj_from_turnover({"a": 1.0}, {"b": 1.0}, min_flux=1e-3)
    assert r_tilde == 1.0
    assert {v["pair_class"] for v in table.values()} == {"one_sided"}
