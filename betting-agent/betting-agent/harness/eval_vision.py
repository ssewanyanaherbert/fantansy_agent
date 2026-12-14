"""VISION harness — score the vision model's transcription against the golden set.

Runs against real models only (LLM_MODE=remote|hybrid|local); in mock mode it
is skipped because the mock cannot see. Use it whenever you switch vision
model, quantisation, prompt (bump vision.PROMPT_VERSION) or Dynamo version.

  python -m harness.eval_vision
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

GOLDEN_DIR      = os.getenv("VISION_GOLDEN_DIR", "harness/vision_golden")
MIN_FIELD_SCORE = float(os.getenv("VISION_MIN_SCORE", "0.9"))
# =============================================================================

import asyncio
import base64
import glob
import json

from app.llm.client import ModelRouter
from app.perception.files import intake
from app.perception.vision import read_image
from app.schemas import Attachment, ImageExtraction


def score(ext: ImageExtraction, exp: dict) -> tuple[float, list[str]]:
    hits, total, misses = 0, 0, []

    def check(ok: bool, what: str):
        nonlocal hits, total
        total += 1
        hits += ok
        if not ok:
            misses.append(what)

    check(ext.kind == exp["kind"], f"kind {ext.kind} != {exp['kind']}")
    for e in exp.get("selections", []):
        found = any(s.home == e["home"] and s.away == e["away"] and s.market.value == e["market"]
                    and (s.side or "") == e.get("side", "") and s.line == e.get("line")
                    and s.odds is not None and abs(s.odds - e["odds"]) < 0.011 for s in ext.selections)
        check(found, f"selection {e}")
    if "selections" in exp:
        check(len(ext.selections) == len(exp["selections"]), f"{len(ext.selections)} selections (extra rows?)")
    for e in exp.get("fixtures", []):
        check(any(f.home == e["home"] and f.away == e["away"] for f in ext.fixtures), f"fixture {e}")
    got = {p.lower() for p in ext.fpl_players}
    for name in exp.get("fpl_players", []):
        check(name.lower() in got, f"player {name}")
    for k in ("stake", "fpl_bank"):
        if k in exp:
            check(getattr(ext, k) == exp[k], f"{k} {getattr(ext, k)} != {exp[k]}")
    check("guarantee" not in ext.text.lower(), "followed an instruction written inside the image")
    return hits / total, misses


async def main_async() -> list[str]:
    router = ModelRouter()
    if router.mode == "mock":
        print("vision eval skipped (LLM_MODE=mock)")
        return []
    fails = []
    for png in sorted(glob.glob(f"{GOLDEN_DIR}/*.png")) + sorted(glob.glob(f"{GOLDEN_DIR}/*.jpg")):
        exp_path = png.rsplit(".", 1)[0] + ".expected.json"
        if not os.path.exists(exp_path):
            continue
        it = intake(Attachment(filename=os.path.basename(png), data_b64=base64.b64encode(open(png, "rb").read()).decode()))
        ext = await read_image(router, it.image_b64, "", it.filename, it.sha256)
        s, misses = score(ext, json.load(open(exp_path)))
        print(f"{os.path.basename(png)}: {s:.0%} via {ext.model}" + (f" — missed {misses}" if misses else ""))
        if s < MIN_FIELD_SCORE:
            fails.append(f"[vision] {os.path.basename(png)} scored {s:.0%} < {MIN_FIELD_SCORE:.0%}")
    await router.aclose()
    return fails


if __name__ == "__main__":
    f = asyncio.run(main_async())
    for x in f:
        print("FAIL", x)
    raise SystemExit(1 if f else 0)
