"""Scraper microservice (Playwright + Chromium). Runs in its own container.

Politeness built in: robots.txt check, per-domain minimum delay, response
cache, one browser context reused, hard timeouts. See config/scraper_sites.yaml
for the terms-of-use note before enabling.
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

SITES_YAML     = os.getenv("SCRAPER_SITES_YAML", "/app/config/scraper_sites.yaml")
MIN_DELAY_S    = float(os.getenv("SCRAPER_MIN_DELAY_S", "4"))
CACHE_TTL_S    = int(os.getenv("SCRAPER_CACHE_TTL_S", str(6 * 3600)))
PAGE_TIMEOUT_MS= int(os.getenv("SCRAPER_PAGE_TIMEOUT_MS", "20000"))
USER_AGENT     = os.getenv("SCRAPER_USER_AGENT", "betting-agent-research/0.1 (contact: you@example.com)")
SITE_ORDER     = os.getenv("SCRAPER_SITE_ORDER", "flashscore,livescore").split(",")
RESPECT_ROBOTS = os.getenv("SCRAPER_RESPECT_ROBOTS", "true").lower() == "true"
# =============================================================================

import asyncio
import time
from datetime import datetime
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
import yaml
from fastapi import FastAPI, HTTPException

app = FastAPI(title="scraper")
_sites = yaml.safe_load(open(SITES_YAML)) if os.path.exists(SITES_YAML) else {}
_cache: dict[str, tuple[float, dict]] = {}
_last_hit: dict[str, float] = {}
_robots: dict[str, RobotFileParser] = {}
_lock = asyncio.Lock()
_browser = None


async def _allowed(url: str) -> bool:
    if not RESPECT_ROBOTS:
        return True
    host = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    if host not in _robots:
        rp = RobotFileParser()
        try:
            async with httpx.AsyncClient(timeout=10, headers={"User-Agent": USER_AGENT}) as c:
                r = await c.get(f"{host}/robots.txt")
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        except Exception:
            rp.parse([])
        _robots[host] = rp
    return _robots[host].can_fetch(USER_AGENT, url)


async def _throttle(url: str):
    host = urlparse(url).netloc
    async with _lock:
        wait = MIN_DELAY_S - (time.monotonic() - _last_hit.get(host, 0))
        if wait > 0:
            await asyncio.sleep(wait)
        _last_hit[host] = time.monotonic()


async def _browser_ctx():
    global _browser
    if _browser is None:
        from playwright.async_api import async_playwright
        pw = await async_playwright().start()
        _browser = await pw.chromium.launch(headless=True)
    return await _browser.new_context(user_agent=USER_AGENT)


def parse_rows(raw_rows: list[dict], site: str, date_format: str) -> list[dict]:
    """Pure function (unit-tested): raw text cells -> clean match dicts."""
    out = []
    for r in raw_rows:
        try:
            scores = [int(s) for s in r["result"] if s.strip().isdigit()][:2]
            if len(scores) != 2:
                continue
            out.append({"date": datetime.strptime(r["date"].strip(), date_format).date().isoformat(),
                        "home": r["home"].strip(), "away": r["away"].strip(),
                        "home_goals": scores[0], "away_goals": scores[1],
                        "competition": (r.get("competition") or "").strip() or None, "site": site})
        except (ValueError, KeyError):
            continue
    return out


async def _scrape(site: str, url: str, limit: int) -> list[dict]:
    cfg = _sites[site]
    sel = cfg["selectors"]
    if not await _allowed(url):
        raise PermissionError(f"robots.txt disallows {url}")
    await _throttle(url)
    ctx = await _browser_ctx()
    try:
        page = await ctx.new_page()
        await page.goto(url, timeout=PAGE_TIMEOUT_MS, wait_until="domcontentloaded")
        await page.wait_for_selector(cfg["wait_for"], timeout=PAGE_TIMEOUT_MS)
        raw = await page.eval_on_selector_all(sel["row"], f"""rows => rows.map(r => ({{
            date: r.querySelector('{sel["date"]}')?.innerText || '',
            home: r.querySelector('{sel["home"]}')?.innerText || '',
            away: r.querySelector('{sel["away"]}')?.innerText || '',
            competition: r.querySelector('{sel["competition"]}')?.innerText || '',
            result: Array.from(r.querySelectorAll('{sel["result"]}')).map(s => s.innerText)
        }}))""")
    finally:
        await ctx.close()
    return parse_rows(raw, site, cfg["date_format"])[:limit]


@app.get("/h2h")
async def h2h(home: str, away: str, limit: int = 10, match_url: str | None = None):
    key = f"{home}|{away}|{limit}"
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL_S:
        return {**hit[1], "cached": True}
    match_url = match_url or _sites.get("match_urls", {}).get(f"{home}|{away}")
    if not match_url:
        raise HTTPException(404, "no match_url configured for this fixture")
    errors = {}
    for site in SITE_ORDER:
        if site not in _sites or not match_url.startswith(_sites[site]["base_url"]):
            continue
        try:
            rows = await _scrape(site, match_url.rstrip("/") + "/" + _sites[site]["h2h_suffix"].lstrip("/"), limit)
            if rows:
                result = {"matches": rows, "site": site}
                _cache[key] = (time.time(), result)
                return result
            errors[site] = "0 rows parsed — selectors probably out of date"
        except Exception as e:
            errors[site] = str(e)
    raise HTTPException(502, {"errors": errors})


@app.get("/health")
async def health():
    return {"ok": True}
