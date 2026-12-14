"""FEATURE ENGINE — turns validated history into model inputs.

  * time-weighted attack/defence ratings (recent games count more)
  * shrinkage to league averages (small samples can't produce wild numbers)
  * head-to-head blended in with a capped, sample-size-dependent weight
  * corners for/against, form points-per-game
The loop can pass `h2h_cap` lower / `shrink_matches` higher when the critic
says the numbers are unstable."""
from __future__ import annotations

from datetime import date

from app import config
from app.schemas import Features, MatchBundle, MatchRecord

H2H_MAX_WEIGHT = 0.35
CORNER_HOME_ADV = 1.05


def _w(r: MatchRecord, ref: date) -> float:
    return 0.5 ** (max((ref - r.match_date).days, 0) / config.FORM_HALF_LIFE_DAYS)


def _team_rates(rows: list[MatchRecord], team: str, ref: date, shrink: float):
    """Weighted goals for/against and corners for/against per match, shrunk."""
    L, C = config.LEAGUE_AVG_GOALS, config.LEAGUE_AVG_CORNERS
    sw = gf = ga = 0.0
    csw = cf = ca = 0.0
    for r in rows:
        w = _w(r, ref)
        home = r.home == team
        gf += w * (r.home_goals if home else r.away_goals)
        ga += w * (r.away_goals if home else r.home_goals)
        sw += w
        if r.home_corners is not None and r.away_corners is not None:
            cf += w * (r.home_corners if home else r.away_corners)
            ca += w * (r.away_corners if home else r.home_corners)
            csw += w
    k = shrink                                   # pseudo-matches at league average
    return ((gf + k * L) / (sw + k), (ga + k * L) / (sw + k),
            (cf + k * C) / (csw + k), (ca + k * C) / (csw + k))


def _ppg(rows: list[MatchRecord], team: str, n: int = 5) -> float:
    pts = []
    for r in rows[-n:]:
        gf, ga = (r.home_goals, r.away_goals) if r.home == team else (r.away_goals, r.home_goals)
        pts.append(3 if gf > ga else 1 if gf == ga else 0)
    return round(sum(pts) / len(pts), 2) if pts else 0.0


def build_features(bundle: MatchBundle, ref: date | None = None, h2h_cap: float = H2H_MAX_WEIGHT,
                   shrink_matches: float = config.SHRINK_MATCHES) -> Features:
    fx = bundle.fixture
    ref = ref or (fx.kickoff.date() if fx.kickoff else date.today())
    L, HA = config.LEAGUE_AVG_GOALS, config.HOME_ADVANTAGE
    h_gf, h_ga, h_cf, h_ca = _team_rates(bundle.home_recent, fx.home, ref, shrink_matches)
    a_gf, a_ga, a_cf, a_ca = _team_rates(bundle.away_recent, fx.away, ref, shrink_matches)

    # multiplicative attack x defence model (Maher / Dixon-Coles style)
    lam_h_form = L * (h_gf / L) * (a_ga / L) * HA
    lam_a_form = L * (a_gf / L) * (h_ga / L) / HA
    cor_h_form = (h_cf + a_ca) / 2 * CORNER_HOME_ADV
    cor_a_form = (a_cf + h_ca) / 2 / CORNER_HOME_ADV

    notes: list[str] = []
    h2h = bundle.h2h
    n = len(h2h)
    h2h_hw = h2h_goals = h2h_corners = None
    w = 0.0
    lam_h, lam_a, cor_h, cor_a = lam_h_form, lam_a_form, cor_h_form, cor_a_form
    if n:
        ws = [_w(r, ref) for r in h2h]
        sw = sum(ws)
        n_eff = sw ** 2 / sum(x * x for x in ws)                 # effective sample size
        w = min(h2h_cap, h2h_cap * n_eff / (n_eff + config.H2H_PRIOR_MATCHES) * 2)
        hs = sum(wi * (r.home_goals if r.home == fx.home else r.away_goals) for wi, r in zip(ws, h2h)) / sw
        as_ = sum(wi * (r.away_goals if r.home == fx.home else r.home_goals) for wi, r in zip(ws, h2h)) / sw
        lam_h = (1 - w) * lam_h_form + w * hs
        lam_a = (1 - w) * lam_a_form + w * as_
        h2h_hw = round(sum(1 for r in h2h if (r.home_goals > r.away_goals and r.home == fx.home)
                           or (r.away_goals > r.home_goals and r.away == fx.home)) / n, 3)
        h2h_goals = round(sum(r.home_goals + r.away_goals for r in h2h) / n, 2)
        crows = [r for r in h2h if r.home_corners is not None]
        if crows:
            h2h_corners = round(sum(r.home_corners + r.away_corners for r in crows) / len(crows), 2)
            cw = w * min(1.0, len(crows) / max(n, 1))
            tot_form = cor_h_form + cor_a_form
            scale = ((1 - cw) * tot_form + cw * h2h_corners) / tot_form
            cor_h, cor_a = cor_h_form * scale, cor_a_form * scale
        notes.append(f"H2H weight {w:.2f} from {n} meetings (effective {n_eff:.1f})")
    else:
        notes.append("no H2H — form-only model")

    return Features(
        home=fx.home, away=fx.away,
        lambda_home=round(lam_h, 4), lambda_away=round(lam_a, 4),
        corners_home=round(cor_h, 3), corners_away=round(cor_a, 3),
        home_form_ppg=_ppg(bundle.home_recent, fx.home), away_form_ppg=_ppg(bundle.away_recent, fx.away),
        h2h_n=n, h2h_home_win_rate=h2h_hw, h2h_avg_goals=h2h_goals, h2h_avg_corners=h2h_corners,
        h2h_weight=round(w, 3), sample_home=len(bundle.home_recent), sample_away=len(bundle.away_recent),
        baseline_lambda_home=round(lam_h_form, 4), baseline_lambda_away=round(lam_a_form, 4), notes=notes,
    )
