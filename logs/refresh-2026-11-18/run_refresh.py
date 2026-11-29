#!/usr/bin/env python3
"""Background refresh job for 2026-11-18 (STEERING 01:05 ET, option (a)).

Waits until 03:05 ET, confirms the eBay Browse quota has reset via the Analytics
`rate_limit` API, then runs the refresh chain one command at a time, checking the
daily call ledger between steps. It never prints or reads secret values (Settings
supplies the keys) and it never commits or edits tracked docs -- it writes a
ready-to-append markdown section plus a JSON summary into this logs directory.

Stop rules honoured here:
  * first Browse search after the reset still 429 -> stop, report, do not loop
  * ledger >= 4600 for today's UTC date -> stop before the next stage
  * Hugging Face / auth failure surfaces -> stop, report
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

REPO = Path("/Users/tyler_rlwajnb/Desktop/Projects/ML_DataScraper/BAC_ML_POKEMON_TEAM")
DATA = REPO.parent / "data" / "cardlab"
RAW = DATA / "raw_ebay"
LOGS = REPO / "logs" / "refresh-2026-11-18"
CARDLAB = REPO / ".venv" / "bin" / "cardlab"

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
TARGET_ET = datetime(2026, 11, 18, 3, 5, tzinfo=ET)
LEDGER = RAW / "call_ledger.json"
LEDGER_CEILING = 4600
RATE_LIMIT_URL = "https://api.ebay.com/developer/analytics/v1_beta/rate_limit/"
TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"

sys.path.insert(0, str(REPO))


def log(message: str) -> None:
    stamp = datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (LOGS / "refresh.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_json(name: str, payload: object) -> None:
    (LOGS / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def ledger_today() -> int:
    if not LEDGER.exists():
        return 0
    try:
        counts = json.loads(LEDGER.read_text(encoding="utf-8"))
    except ValueError:
        return 0
    key = datetime.now(UTC).date().isoformat()
    return int(counts.get(key, 0))


def sleep_until(target: datetime) -> None:
    while True:
        remaining = (target - datetime.now(ET)).total_seconds()
        if remaining <= 0:
            return
        chunk = min(remaining, 600)
        log(f"waiting {int(remaining // 60)} min until {target.strftime('%H:%M %Z')}")
        time.sleep(chunk)


def _token(client: httpx.Client, settings) -> str:
    response = client.post(
        TOKEN_URL,
        auth=(settings.ebay_client_id, settings.ebay_client_secret),
        data={
            "grant_type": "client_credentials",
            "scope": "https://api.ebay.com/oauth/api_scope",
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    response.raise_for_status()
    return str(response.json()["access_token"])


def browse_quota(settings) -> dict:
    """Ask the Analytics API for the Browse call quota. Returns a dict; never raises on 4xx."""
    with httpx.Client(timeout=30) as client:
        bearer = _token(client, settings)
        response = client.get(
            RATE_LIMIT_URL,
            headers={"Authorization": f"Bearer {bearer}", "Accept": "application/json"},
        )
    if response.status_code != 200:
        return {"status": response.status_code, "body": response.text[:400]}
    limits = response.json().get("rateLimits", [])
    browse = [
        entry
        for entry in limits
        if "browse" in str(entry.get("apiName", "")).lower()
        or "browse" in str(entry.get("apiContext", "")).lower()
    ]
    return {"status": 200, "browse": browse or limits}


def probe_search(settings) -> dict:
    """One Browse search. Returns {'status': int, 'body': str}. Bypasses the ledger."""
    with httpx.Client(timeout=30) as client:
        bearer = _token(client, settings)
        response = client.get(
            "https://api.ebay.com/buy/browse/v1/item_summary/search",
            params={"q": "Pikachu 025/198 PSA", "category_ids": "183454", "limit": 1},
            headers={
                "Authorization": f"Bearer {bearer}",
                "X-EBAY-C-MARKETPLACE-ID": "EBAY_US",
            },
        )
    return {"status": response.status_code, "body": response.text[:400]}


def usable_counts() -> dict:
    import pandas as pd

    path = DATA / "measured.parquet"
    if not path.exists():
        return {}
    frame = pd.read_parquet(path)
    usable = frame[
        frame.duplicate_of.isna()
        & (frame.register_quality >= 0.6)
        & (frame.grader == "PSA")
        & (frame.grade_source == "title")
        & (frame.match_confidence != "mismatch")
    ]
    out = {str(g): int(usable[usable.grade_raw == g]["item_id"].nunique()) for g in (8, 9, 10)}
    out["total_8_9_10"] = out["8"] + out["9"] + out["10"]
    out["registered_photos"] = int((frame.register_quality >= 0.6).sum())
    return out


def snapshot() -> dict:
    import pandas as pd

    def lines(path: Path) -> int:
        if not path.exists():
            return 0
        with path.open("rb") as handle:
            return sum(1 for _ in handle)

    def distinct_items(path: Path) -> int:
        if not path.exists():
            return 0
        items: set[str] = set()
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                item = row.get("item_id") or row.get("legacy_item_id") or row.get("itemId")
                if item:
                    items.add(str(item))
        return len(items)

    def files(directory: Path, suffix: str = "") -> int:
        if not directory.exists():
            return 0
        return sum(1 for p in directory.rglob(f"*{suffix}") if p.is_file())

    snap = {
        "raw_sv01_rows": lines(RAW / "sv01.jsonl"),
        "raw_distinct_listings": distinct_items(RAW / "sv01.jsonl"),
        "gallery_rows": lines(RAW / "galleries.jsonl"),
        "photo_files": files(DATA / "photos"),
        "ledger": json.loads(LEDGER.read_text()) if LEDGER.exists() else {},
        "usable": usable_counts(),
    }
    corpus = DATA / "corpus.parquet"
    if corpus.exists():
        frame = pd.read_parquet(corpus)
        snap["corpus_rows"] = int(len(frame))
        snap["corpus_distinct_listings"] = int(frame["item_id"].nunique())
        snap["corpus_distinct_photos"] = int(frame["photo_id"].nunique())
    return snap


CHAIN = [
    ("collect --graded --refresh", [CARDLAB, "collect", "--graded", "--refresh"]),
    ("collect --refresh", [CARDLAB, "collect", "--refresh"]),
    ("galleries", [CARDLAB, "galleries"]),
    ("fetch --limit-per-card 25", [CARDLAB, "fetch", "--limit-per-card", "25"]),
    ("ingest", [CARDLAB, "ingest"]),
    ("process", [CARDLAB, "process"]),
    ("dataset", [CARDLAB, "dataset"]),
]


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    log("refresh job armed")

    from cardlab.config import get_settings

    settings = get_settings()
    if not (settings.ebay_client_id and settings.ebay_client_secret):
        log("STOP: eBay key names unset (cardlab env-check)")
        write_json("status.json", {"outcome": "stopped", "why": "ebay keys unset"})
        return 2

    sleep_until(TARGET_ET)

    # Wait (bounded) for the Browse quota to reset before spending anything.
    deadline = TARGET_ET + timedelta(minutes=120)
    quota = {}
    while True:
        try:
            quota = browse_quota(settings)
        except Exception as error:  # noqa: BLE001 - diagnostics only
            quota = {"error": f"{type(error).__name__}: {error}"}
        log(f"getRateLimits browse: {json.dumps(quota)[:600]}")
        # ``remaining`` lives on the resource's rate entries, not on the API-level
        # entry (apiContext / apiName / resources): healthy means the buy.browse
        # resource has a rate with headroom left.
        healthy = any(
            rate.get("remaining", 0) > 0
            for api in quota.get("browse", []) if isinstance(api, dict)
            for res in api.get("resources", []) if res.get("name") == "buy.browse"
            for rate in res.get("rates", [])
        )
        if quota.get("status") == 200 and (healthy or not quota.get("browse")):
            break
        if datetime.now(ET) >= deadline:
            log("STOP: Browse quota never showed headroom within 2 h of the reset")
            write_json("status.json", {"outcome": "stopped", "why": "no quota headroom", "quota": quota})
            return 3
        time.sleep(300)

    probe = probe_search(settings)
    log(f"post-reset probe: {probe['status']} {probe['body'][:300]}")
    if probe["status"] == 429:
        log("STOP: first Browse search after the reset still returns 429; chain not started")
        write_json("status.json", {"outcome": "stopped", "why": "429 after reset", "probe": probe, "quota": quota})
        return 4

    before = snapshot()
    write_json("snapshot-before.json", before)
    log(f"before: {json.dumps(before)}")

    results = []
    for name, command in CHAIN:
        used = ledger_today()
        if used >= LEDGER_CEILING:
            log(f"STOP: ledger {used} >= {LEDGER_CEILING} before '{name}'")
            results.append({"stage": name, "outcome": "skipped-ledger-ceiling", "ledger": used})
            write_json("status.json", {"outcome": "stopped", "why": "ledger ceiling", "stages": results})
            return 5
        log(f"START {name} (ledger {used})")
        started = time.time()
        with (LOGS / f"{name.split()[0]}-{len(results) + 1}.out").open("w", encoding="utf-8") as out:
            completed = subprocess.run(command, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
        elapsed = int(time.time() - started)
        tail = ""
        try:
            lines = (LOGS / f"{name.split()[0]}-{len(results) + 1}.out").read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            tail = " | ".join(lines[-6:])[:1500]
        except OSError:
            pass
        entry = {
            "stage": name,
            "returncode": completed.returncode,
            "seconds": elapsed,
            "ledger_after": ledger_today(),
            "tail": tail,
        }
        results.append(entry)
        log(f"END {name} rc={completed.returncode} {elapsed}s ledger={entry['ledger_after']}")

        lowered = tail.lower()
        if "401" in lowered or "invalid_client" in lowered or "unauthorized" in lowered:
            log(f"STOP: auth failure during '{name}'")
            write_json("status.json", {"outcome": "stopped", "why": "auth failure", "stages": results})
            return 6
        if "huggingface" in lowered or "gated repo" in lowered or "401 client error" in lowered and "hugging" in lowered:
            log(f"STOP: Hugging Face access failure during '{name}'")
            write_json("status.json", {"outcome": "stopped", "why": "hf auth failure", "stages": results})
            return 7
        if "429" in lowered and "too many requests" in lowered:
            log(f"STOP: 429 during '{name}'; not looping")
            write_json("status.json", {"outcome": "stopped", "why": f"429 during {name}", "stages": results})
            return 8
        if completed.returncode != 0:
            log(f"STOP: '{name}' exited {completed.returncode}")
            write_json("status.json", {"outcome": "stopped", "why": f"{name} rc={completed.returncode}", "stages": results})
            return 9

    after = snapshot()
    write_json("snapshot-after.json", after)

    before_usable = before.get("usable", {})
    after_usable = after.get("usable", {})
    new_listings = after.get("raw_distinct_listings", 0) - before.get("raw_distinct_listings", 0)
    new_rows = after.get("raw_sv01_rows", 0) - before.get("raw_sv01_rows", 0)
    new_photos = after.get("photo_files", 0) - before.get("photo_files", 0)
    new_corpus = after.get("corpus_distinct_listings", 0) - before.get("corpus_distinct_listings", 0)
    calls = ledger_today()

    def cell(counts: dict, grade: str) -> str:
        return f"{counts.get(grade, 0):,}"

    section = f"""## Data refresh (2026-11-18)

Today's eBay budget after the 03:05 ET quota reset, spent one command at a time
(`collect --graded --refresh`, `collect --refresh`, `galleries`, `fetch --limit-per-card 25`,
`ingest`, `process`, `dataset`). Generated by `logs/refresh-2026-11-18/run_refresh.py`; raw stage
output is beside it.

**eBay calls used: {calls:,}** of the 4,800 daily cap (`data/cardlab/raw_ebay/call_ledger.json`,
UTC date 2026-11-18).

| New since the last refresh | Count |
|---|---|
| New Browse listing rows in `sv01.jsonl` | {new_rows:,} |
| New distinct listings | {new_listings:,} |
| New distinct listings reaching the corpus | {new_corpus:,} |
| New photos downloaded | {new_photos:,} |

"Usable genuine" = at least one single photo with `register_quality >= 0.6`, `grader == "PSA"`, the
grade from the title, and `match_confidence != "mismatch"`; counted as distinct listings.

| PSA grade | Before | After | Δ |
|---|---|---|---|
| 8 | {cell(before_usable, '8')} | {cell(after_usable, '8')} | {after_usable.get('8', 0) - before_usable.get('8', 0):+,} |
| 9 | {cell(before_usable, '9')} | {cell(after_usable, '9')} | {after_usable.get('9', 0) - before_usable.get('9', 0):+,} |
| 10 | {cell(before_usable, '10')} | {cell(after_usable, '10')} | {after_usable.get('10', 0) - before_usable.get('10', 0):+,} |
| **8 / 9 / 10** | **{before_usable.get('total_8_9_10', 0):,}** | **{after_usable.get('total_8_9_10', 0):,}** | **{after_usable.get('total_8_9_10', 0) - before_usable.get('total_8_9_10', 0):+,}** |

Registered photos (single photo, `register_quality >= 0.6`): {before_usable.get('registered_photos', 0):,}
before, {after_usable.get('registered_photos', 0):,} after.
"""
    (LOGS / "results-section.md").write_text(section, encoding="utf-8")
    write_json(
        "status.json",
        {
            "outcome": "complete",
            "calls_used": calls,
            "before": before_usable,
            "after": after_usable,
            "new_listings": new_listings,
            "new_rows": new_rows,
            "new_photos": new_photos,
            "stages": results,
        },
    )
    log(f"COMPLETE calls={calls} before={before_usable} after={after_usable}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - a crash must leave a readable trace
        LOGS.mkdir(parents=True, exist_ok=True)
        with (LOGS / "refresh.log").open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc() + "\n")
        write_json("status.json", {"outcome": "crashed", "traceback": traceback.format_exc()})
        raise
