"""Walk-forward BACKTEST — the main harness gate for the prediction engine.

For every match, the model only sees matches played *before* it (no leakage),
predicts, and is scored. Compared against a naive baseline (running base
rates). CI fails if the model stops beating the baseline or loses calibration.

Run:
  python -m harness.backtest                       # synthetic smoke test
  BACKTEST_CSV_GLOB="data/history/*.csv" python -m harness.backtest
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

CSV_GLOB        = os.getenv("BACKTEST_CSV_GLOB", "")       # empty -> synthetic league
WARMUP_MATCHES  = int(os.getenv("BACKTEST_WARMUP", "120"))
MAX_MATCHES     = int(os.getenv("BACKTEST_MAX", "3000"))
REPORT_PATH     = os.getenv("BACKTEST_REPORT", "data/backtest_report.json")
GOAL_LINE       = float(os.getenv("BACKTEST_GOAL_LINE", "2.5"))
CORNER_LINE     = float(os.getenv("BACKTEST_CORNER_LINE", "9.5"))
# gates (harness/thresholds.json overrides these if present)
MAX_ECE_1X2     = 0.05
# =============================================================================

import glob
import json
import math
from collections import defaultdict

import numpy as np

from app import config
from app.pipeline.features import build_features
from app.pipeline.prediction import corners_dist, line_probs, outcome_probs, score_matrix
from app.schemas import FixtureInfo, MatchBundle, MatchRecord


def load_records() -> list[MatchRecord]:
    if not CSV_GLOB:
        from harness.synthetic import simulate
        return simulate()
    from app.jobs.ingest_history import parse_football_data_csv
    rows = []
    for p in glob.glob(CSV_GLOB):
        rows += parse_football_data_csv(open(p, encoding="latin-1").read())
    return sorted(rows, key=lambda r: r.match_date)


def _logloss(p, y):
    return -math.log(max(p[y], 1e-12))


def _brier(p, y):
    return sum((p[i] - (1 if i == y else 0)) ** 2 for i in range(len(p)))


def _rps(p, y):
    cp, co, s = 0.0, 0.0, 0.0
    for i in range(len(p) - 1):
        cp += p[i]; co += 1 if i == y else 0
        s += (cp - co) ** 2
    return s / (len(p) - 1)


def run(records: list[MatchRecord]) -> dict:
    by_team: dict[str, list[MatchRecord]] = defaultdict(list)
    by_pair: dict[frozenset, list[MatchRecord]] = defaultdict(list)
    counts = np.array([1.0, 1.0, 1.0])                      # running H/D/A base rates (Laplace)
    over_rate = [1.0, 2.0]
    m_ll, b_ll, m_br, b_br, m_rps, b_rps = [], [], [], [], [], []
    ou_m, ou_b, cor_m, cor_b = [], [], [], []
    bins = defaultdict(lambda: [0.0, 0.0, 0])                # calibration on home-win prob
    scored = 0
    for idx, r in enumerate(records[:MAX_MATCHES]):
        hist_h, hist_a = by_team[r.home], by_team[r.away]
        if idx >= WARMUP_MATCHES and len(hist_h) >= config.MIN_RECENT_MATCHES and len(hist_a) >= config.MIN_RECENT_MATCHES:
            b = MatchBundle(fixture=FixtureInfo(home=r.home, away=r.away),
                            h2h=by_pair[frozenset((r.home, r.away))][-10:],
                            home_recent=hist_h[-config.RECENT_MATCHES:], away_recent=hist_a[-config.RECENT_MATCHES:])
            f = build_features(b, ref=r.match_date)
            m = score_matrix(f.lambda_home, f.lambda_away)
            p = list(outcome_probs(m))
            y = 0 if r.home_goals > r.away_goals else 1 if r.home_goals == r.away_goals else 2
            base = list(counts / counts.sum())
            m_ll.append(_logloss(p, y)); b_ll.append(_logloss(base, y))
            m_br.append(_brier(p, y)); b_br.append(_brier(base, y))
            m_rps.append(_rps(p, y)); b_rps.append(_rps(base, y))
            k = min(int(p[0] * 10), 9)
            bins[k][0] += p[0]; bins[k][1] += 1 if y == 0 else 0; bins[k][2] += 1
            tot = np.zeros(2 * m.shape[0] - 1)
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    tot[i + j] += m[i, j]
            po, _, _ = line_probs(tot, GOAL_LINE)
            yo = 1 if r.home_goals + r.away_goals > GOAL_LINE else 0
            ou_m.append((po - yo) ** 2); ou_b.append((over_rate[0] / over_rate[1] - yo) ** 2)
            if r.home_corners is not None and r.away_corners is not None:
                pc, _, _ = line_probs(corners_dist(f.corners_home + f.corners_away), CORNER_LINE)
                yc = 1 if r.home_corners + r.away_corners > CORNER_LINE else 0
                cor_m.append((pc - yc) ** 2); cor_b.append((0.5 - yc) ** 2)
            scored += 1
        # update state AFTER predicting (walk-forward)
        y_now = 0 if r.home_goals > r.away_goals else 1 if r.home_goals == r.away_goals else 2
        counts[y_now] += 1
        over_rate[0] += 1 if r.home_goals + r.away_goals > GOAL_LINE else 0
        over_rate[1] += 1
        by_team[r.home].append(r); by_team[r.away].append(r)
        by_pair[frozenset((r.home, r.away))].append(r)

    calib = [{"bin": f"{k/10:.1f}-{(k+1)/10:.1f}", "n": n, "avg_pred": round(ps / n, 3), "observed": round(os_ / n, 3)}
             for k, (ps, os_, n) in sorted(bins.items()) if n]
    total = sum(c["n"] for c in calib) or 1
    ece = sum(c["n"] / total * abs(c["avg_pred"] - c["observed"]) for c in calib)
    mean = lambda xs: round(float(np.mean(xs)), 4) if xs else None
    return {
        "matches_scored": scored,
        "1x2": {"logloss_model": mean(m_ll), "logloss_baseline": mean(b_ll),
                "brier_model": mean(m_br), "brier_baseline": mean(b_br),
                "rps_model": mean(m_rps), "rps_baseline": mean(b_rps), "ece_home_win": round(ece, 4)},
        f"over_{GOAL_LINE}": {"brier_model": mean(ou_m), "brier_baseline": mean(ou_b)},
        f"corners_over_{CORNER_LINE}": {"brier_model": mean(cor_m), "brier_baseline": mean(cor_b), "n": len(cor_m)},
        "calibration_home_win": calib,
    }


def gate(report: dict) -> list[str]:
    th = {"max_ece_1x2": MAX_ECE_1X2}
    if os.path.exists("harness/thresholds.json"):
        th.update(json.load(open("harness/thresholds.json")))
    fails = []
    x = report["1x2"]
    if x["logloss_model"] is None:
        return ["no matches scored"]
    if x["logloss_model"] >= x["logloss_baseline"]:
        fails.append(f"1X2 log loss {x['logloss_model']} not better than baseline {x['logloss_baseline']}")
    if x["rps_model"] >= x["rps_baseline"]:
        fails.append(f"1X2 RPS {x['rps_model']} not better than baseline {x['rps_baseline']}")
    if x["ece_home_win"] > th["max_ece_1x2"]:
        fails.append(f"calibration error {x['ece_home_win']} > {th['max_ece_1x2']}")
    return fails


def main():
    report = run(load_records())
    report["gate_failures"] = gate(report)
    os.makedirs(os.path.dirname(REPORT_PATH) or ".", exist_ok=True)
    json.dump(report, open(REPORT_PATH, "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "calibration_home_win"}, indent=2))
    raise SystemExit(1 if report["gate_failures"] else 0)


if __name__ == "__main__":
    main()
