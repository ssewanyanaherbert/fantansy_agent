"""Review a user's EXISTING FPL squad (e.g. read from a screenshot):
match names to FPL players, pick the best XI + captain from that squad, and
suggest the single best free transfer within the bank."""
# =============================================================================
# CONFIG
# =============================================================================
NAME_MATCH_CUTOFF   = 0.82     # difflib similarity for fuzzy name matching
TRANSFER_SHORTLIST  = 10       # candidate swaps re-scored exactly with the optimiser
MIN_TRANSFER_GAIN   = 0.5      # expected points; below this, advise rolling the transfer
# =============================================================================


import difflib
import unicodedata
from collections import Counter
from dataclasses import dataclass

from app.fantasy.optimizer import SQUAD_SLOTS, Player, SquadResult, optimise


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower().strip()


def match_names(names: list[str], players: list[Player]) -> tuple[list[Player], list[str]]:
    by_name: dict[str, list[Player]] = {}
    for p in players:
        by_name.setdefault(_plain(p.name), []).append(p)
    found, missing = [], []
    for n in names:
        key = _plain(n)
        cands = by_name.get(key)
        if not cands:
            close = difflib.get_close_matches(key, by_name.keys(), n=1, cutoff=NAME_MATCH_CUTOFF)
            cands = by_name.get(close[0]) if close else None
        if cands and len(cands) == 1 and cands[0] not in found:
            found.append(cands[0])
        else:
            missing.append(n if not cands else f"{n} (ambiguous)")
    return found, missing


@dataclass
class SquadReview:
    squad: list[Player]
    missing: list[str]
    best: SquadResult | None
    transfer_out: Player | None = None
    transfer_in: Player | None = None
    transfer_gain: float = 0.0
    note: str = ""


def _best_xi(squad: list[Player]) -> SquadResult:
    return optimise(squad, budget=10_000.0, max_per_club=15)


def review(names: list[str], players: list[Player], bank: float | None) -> SquadReview:
    squad, missing = match_names(names, players)
    if Counter(p.position for p in squad) != SQUAD_SLOTS:
        return SquadReview(squad, missing, None,
                           note=f"I could match {len(squad)} of 15 players, so I can't pick a full XI yet.")
    best = _best_xi(squad)
    bank = bank or 0.0
    ids = {p.id for p in squad}
    clubs = Counter(p.team for p in squad)
    shortlist = []
    for out in squad:
        for cand in players:
            if cand.id in ids or cand.position != out.position or cand.price > out.price + bank:
                continue
            if cand.team != out.team and clubs[cand.team] >= 3:
                continue
            shortlist.append((cand.xpts - out.xpts, out, cand))
    shortlist.sort(key=lambda x: -x[0])
    best_gain, best_swap = 0.0, None
    for _, out, cand in shortlist[:TRANSFER_SHORTLIST]:
        new = _best_xi([p for p in squad if p.id != out.id] + [cand])
        gain = new.expected_points - best.expected_points
        if gain > best_gain:
            best_gain, best_swap = gain, (out, cand)
    r = SquadReview(squad, missing, best)
    if best_swap and best_gain >= MIN_TRANSFER_GAIN:
        r.transfer_out, r.transfer_in, r.transfer_gain = best_swap[0], best_swap[1], round(best_gain, 2)
    else:
        r.note = "No single transfer adds enough this gameweek — consider rolling it."
    return r
