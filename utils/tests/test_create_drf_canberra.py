"""Adaptive DRF examples. Fixed tests are archived under archive/2026-11-26."""
import pandas as pd
import pytest

from dpfa.utils.flux_utils import adjusted_bounds, classify_canberra_magnitude, create_DRF


def classify(rows):
    return create_DRF(pd.DataFrame(rows, columns=['reaction_id', 'flux_control',
                                                   'flux_experimental'])).set_index('reaction_id')


def test_activity_signs_and_threshold():
    out = classify([('zero', 0, 0), ('on', 0, 2), ('off', 2, 0),
                    ('reverse', -2, 2), ('at', 1e-6, 1e-6),
                    ('below', .999e-6, .999e-6)])
    assert out.DRF_class.to_dict() == dict(zero='Inactive', on='On', off='Off',
                                           reverse='Reversed', at='Unchanged', below='Inactive')
    assert out.loc['reverse', 'u_r'] == 1


def test_full_continuous_median_and_zero_background():
    out = classify([('flat1', 2, 2), ('flat2', 3, 3), ('rise', 1, 2),
                    ('fall', -2, -1)])
    assert out.C_tilde.iloc[0] == pytest.approx(0)
    assert out.loc['flat1', 'DRF_class'] == 'Unchanged'
    assert out.loc['rise', 'C_r'] == pytest.approx(1 / 3)
    assert out.loc['rise', 'DRF_category'] == 'Major Increased'
    assert out.loc['fall', 'DRF_category'] == 'Minor Decreased'
    assert out.loc['rise', 'u_r'] == pytest.approx(1 / 3)
    assert out.loc['fall', 'u_r'] == pytest.approx(1 / 3)
    assert bool(out.background_negligible.all())


def test_zero_background_keeps_expected_before_major_minor_split():
    df = pd.DataFrame({'flux_control': [1, 1, 2, 1],
                       'flux_experimental': [1, 1.01, 1, 2]})
    table, _ = classify_canberra_magnitude(df, background=(0, -.01, .01))
    assert table.DRF_category.tolist() == [
        'Unchanged', 'Expected Increased', 'Minor Decreased', 'Major Increased'
    ]


def test_expected_and_deviation():
    out = classify([('bg1', 1, 2), ('bg2', 3, 6), ('bg3', 2, 4),
                    ('same', 4, 8), ('more', 1, 4), ('less', 4, 6),
                    ('against', 2, 1)])
    assert out.C_tilde.iloc[0] == pytest.approx(1 / 3)
    assert out.loc['same', 'DRF_class'] == 'Expected'
    assert out.loc['more', 'DRF_class'] == 'Major'
    assert out.loc['less', 'DRF_class'] == 'Minor'
    assert out.loc['against', 'DRF_class'] == 'Counter'
    assert out.loc['more', 'u_r'] == pytest.approx(abs(out.loc['more', 'C_adj']))


def test_tolerance_and_boundary():
    out = classify([('edge', 1., 1. + 2e-6), ('outside', 1., 1. + 2.1e-6),
                    ('near_activity', 1e-6, 2e-6), ('both_at', 1e-6, 1e-6)])
    assert out.loc['edge', 'C_r_minus'] == pytest.approx(0, abs=1e-16)
    assert out.loc['edge', 'DRF_class'] == 'Unchanged'
    assert out.loc['outside', 'DRF_class'] != 'Unchanged'
    assert out.loc['near_activity', 'C_r_tolerance'] == pytest.approx(2 / 3)


def test_adjusted_bounds_numeric():
    out = classify([('a', 1, 2), ('b', 1, 2), ('c', 1, 2)])
    r = out.loc['a']
    lo = (r.C_r_minus - r.C_tilde_plus) / (1 - r.C_r_minus * r.C_tilde_plus)
    hi = (r.C_r_plus - r.C_tilde_minus) / (1 - r.C_r_plus * r.C_tilde_minus)
    assert r.C_adj == pytest.approx(0)
    assert r.C_adj_minus == pytest.approx(lo)
    assert r.C_adj_plus == pytest.approx(hi)
    assert lo < 0 < hi
    assert r.DRF_class == 'Expected'
    low, high = adjusted_bounds(-.2, .4, -.1, .1)
    assert low == pytest.approx(-.3 / 1.02)
    assert high == pytest.approx(.5 / 1.04)


def test_negative_flux_magnitudes():
    out = classify([('a', -1, -2), ('b', 1, 2), ('c', 2, 4)])
    assert out.loc['a', 'C_r'] == pytest.approx(1 / 3)
    assert out.loc['a', 'DRF_class'] == 'Expected'


def test_external_growth_background_replaces_panel_median_and_bounds():
    df = pd.DataFrame({'flux_control': [1, 2, 3, 0],
                       'flux_experimental': [2, 2, 3, 1]})
    c_mu = 1 / 3
    table, background = classify_canberra_magnitude(df, background=(c_mu, c_mu, c_mu))
    assert background == c_mu
    assert table.C_tilde_minus.eq(c_mu).all()
    assert table.C_tilde_plus.eq(c_mu).all()
    assert table.DRF_class.tolist() == ['Expected', 'Unchanged', 'Unchanged', 'On']
    assert table.C_adj.iloc[0] == pytest.approx(0)
