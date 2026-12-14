import numpy as np
import pytest

from app.pipeline.prediction import answer_markets, corners_dist, line_probs, outcome_probs, predict, score_matrix
from app.schemas import Features, MarketQuery, MarketType


def feats(lh=1.6, la=1.1, ch=5.5, ca=4.5):
    return Features(home="Arsenal", away="Chelsea", lambda_home=lh, lambda_away=la, corners_home=ch,
                    corners_away=ca, home_form_ppg=2.0, away_form_ppg=1.4, h2h_n=6, sample_home=12,
                    sample_away=12, baseline_lambda_home=lh, baseline_lambda_away=la)


def test_score_matrix_is_a_distribution():
    m = score_matrix(1.7, 0.9)
    assert m.min() >= 0 and m.sum() == pytest.approx(1.0)
    assert sum(outcome_probs(m)) == pytest.approx(1.0)


def test_stronger_home_team_is_favoured():
    ph, _, pa = outcome_probs(score_matrix(2.2, 0.7))
    assert ph > 0.6 > pa


def test_whole_line_push_accounts_for_all_mass():
    tot = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    o, u, push = line_probs(tot, 2.0)
    assert o + u + push == pytest.approx(1.0) and push == pytest.approx(0.3)


def test_corners_distribution_mean():
    d = corners_dist(10.2)
    assert float((np.arange(len(d)) * d).sum()) == pytest.approx(10.2, abs=0.05)


def test_answer_markets_maps_user_question():
    p = predict(feats(), extra_goal_lines=(3.0,), extra_corner_lines=(11.5,))
    rows = answer_markets([MarketQuery(market=MarketType.over_under, line=3.0, side="over"),
                           MarketQuery(market=MarketType.corners_over_under, line=11.5),
                           MarketQuery(market=MarketType.result_1x2, side="Arsenal")], p)
    labels = [r.selection for r in rows]
    assert "Over 3.0 goals" in labels and rows[0].push_probability is not None
    assert "Over 11.5 corners" in labels and "Under 11.5 corners" in labels
    assert any(lbl.startswith("Home win (Arsenal)") for lbl in labels)


def test_double_chance_consistent_with_1x2():
    p = predict(feats())
    dc = {m.selection: m.probability for m in p.markets if m.market == "double_chance"}
    assert dc["Arsenal or draw"] == pytest.approx(p.p_home + p.p_draw, abs=2e-4)
