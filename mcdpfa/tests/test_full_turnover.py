"""Scheme C: full turnover and global, rather than pathway-local, switches."""
import pandas as pd
import pytest
from dpfa.mcdpfa.core import analyze_mets_turnover
from dpfa.mcdpfa.tests.test_specificity import FakeMetabolite, FakeReaction, FakeModel, FakePathwayDB
from dpfa.utils.turnover import metabolite_turnover_switches


def test_global_switch_allows_route_replacement_and_local_switches():
    exp = {('local','P1'): 3., ('swap','P1'): 2., ('on','P1'): 1., ('tiny','P1'): 1e-20}
    ctrl = {('local','P2'): 4., ('swap','P2'): 2., ('off','P2'): 1.}
    assert metabolite_turnover_switches(exp,ctrl) == {'on','off','tiny'}
    assert metabolite_turnover_switches({}, {}) == set()


def test_switch_scope_includes_paths_excluded_from_display_and_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr('dpfa.mcdpfa.plots.plot_fluxsum_log2fc_heatmap',lambda *a,**k:None)
    local,whole = FakeMetabolite('local_c'),FakeMetabolite('whole_c')
    on=FakeReaction('ON',[local,whole]);elsewhere=FakeReaction('OTHER',[local])
    models=[FakeModel([on,elsewhere],[local,whole],f) for f in [{'ON':0.,'OTHER':4.},{'ON':3.,'OTHER':4.}]]
    df,_,_=analyze_mets_turnover(models[0],models[1],models[0],FakePathwayDB({'ON':['P1','P2'],'OTHER':['excluded']}),
        str(tmp_path),exclude_subsystems=['excluded'],pathways_filter=['P1','P2'],metabolite_weighting='none',
        drf_df=pd.DataFrame({'reaction_id':['ON','OTHER'],'DRF_category':['On','Unchanged']}))
    assert set(df['Metabolic Pathways']) == {'P1','P2'}
    assert not df.loc[df.metabolite_id.eq('local_c'),'metabolite_switch'].any()
    assert df.loc[df.metabolite_id.eq('whole_c'),'metabolite_switch'].all()
    assert df.T_experimental.eq(3.).all()
    assert df.pair_class.eq('one_sided').all()
    assert not df.selected_metabolite.any()
