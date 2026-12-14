"""FPL data loader (official public JSON endpoints, cached).

  /bootstrap-static/   players, teams, gameweeks
  /fixtures/?event=N   fixtures + difficulty ratings for gameweek N
"""
from __future__ import annotations

import httpx

from app import config
from app.fantasy.optimizer import Player, expected_points


async def load_gameweek(gameweek: int | None = None) -> tuple[int, list[Player]]:
    async with httpx.AsyncClient(timeout=20, headers={"User-Agent": config.SCRAPER_USER_AGENT}) as c:
        boot = (await c.get(f"{config.FPL_API_URL}/bootstrap-static/")).json()
        if gameweek is None:
            gameweek = next((e["id"] for e in boot["events"] if e.get("is_next")), None) \
                or next(e["id"] for e in boot["events"] if e.get("is_current"))
        fixtures = (await c.get(f"{config.FPL_API_URL}/fixtures/", params={"event": gameweek})).json()
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    finished = sum(1 for e in boot["events"] if e.get("finished"))
    diffs: dict[int, list[int]] = {tid: [] for tid in teams}
    for f in fixtures:
        diffs[f["team_h"]].append(f["team_h_difficulty"])
        diffs[f["team_a"]].append(f["team_a_difficulty"])
    players = []
    for e in boot["elements"]:
        if e["element_type"] not in (1, 2, 3, 4):        # skip non-player element types (e.g. managers)
            continue
        p = Player(id=e["id"], name=e["web_name"], team=teams[e["team"]], position=e["element_type"],
                   price=e["now_cost"] / 10, ppg=float(e["points_per_game"] or 0), form=float(e["form"] or 0),
                   minutes=e["minutes"], status=e["status"], chance_next=e.get("chance_of_playing_next_round"),
                   fixture_difficulties=diffs.get(e["team"], []))
        p.xpts = expected_points(p, finished)
        players.append(p)
    return gameweek, players
