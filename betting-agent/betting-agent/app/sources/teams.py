"""Team-name normalisation shared by every source."""
from __future__ import annotations

import os
import re
from functools import lru_cache

import yaml

ALIASES_YAML = os.getenv("TEAM_ALIASES_YAML", "config/team_aliases.yaml")


@lru_cache(maxsize=1)
def _alias_map() -> dict[str, str]:
    try:
        with open(ALIASES_YAML) as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError:
        data = {}
    m: dict[str, str] = {}
    for canon, aliases in data.items():
        m[_norm(canon)] = canon
        for a in aliases or []:
            m[_norm(a)] = canon
    return m


def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(fc|afc|cf|sc)\b", lambda x: x.group(0), s)
    return re.sub(r"\s+", " ", s)


def find_teams_in_text(text: str) -> list[str]:
    """Known teams mentioned in free text, in order of appearance.
    Longest alias wins ('man city' before 'city'); aliases of 3 letters or fewer
    (team codes like NEW, SUN) only match when typed in capitals, so the words
    'new' or 'sun' in a sentence are not mistaken for teams."""
    low = text.lower()
    taken = [False] * len(low)
    hits: list[tuple[int, str]] = []
    for alias, canon in sorted(_alias_map().items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(rf"(?<![\w']){re.escape(alias)}(?![\w'])", low):
            s, e = m.span()
            if any(taken[s:e]):
                continue
            if len(alias) <= 3 and text[s:e] != text[s:e].upper():
                continue
            for i in range(s, e):
                taken[i] = True
            hits.append((s, canon))
    seen, ordered = set(), []
    for _, canon in sorted(hits):
        if canon not in seen:
            seen.add(canon)
            ordered.append(canon)
    return ordered


def canonical_team(name: str) -> str:
    n = _norm(name)
    amap = _alias_map()
    if n in amap:
        return amap[n]
    stripped = re.sub(r"\b(fc|afc|cf)\b", "", n).strip()
    if stripped in amap:
        return amap[stripped]
    name = re.sub(r"\s+", " ", name.strip())
    return name.title() if name.islower() else name
