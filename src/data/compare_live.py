"""Compares the dump links of sample articles with the live Turkish Wikipedia.

Reads the samples/*.txt files written by trwiki_feasibility.py and fetches the current
links of each article from the Wikimedia API. The API also resolves redirects and drops
non-existent pages (red links), so both sides are compared under the same rules.
Differences are listed for manual review.
"""
import sys
import time
from pathlib import Path

import requests

from data.download import USER_AGENT
from data.trwiki import DUMP_DATE, MAIN_NAMESPACE
from paths import INTERIM_DIR

SAMPLE_DIR = INTERIM_DIR / "trwiki_feasibility" / "samples"
API_URL = "https://tr.wikipedia.org/w/api.php"
MAX_LISTED = 15   # maximum number of differences to show in each direction
REQUEST_DELAY = 1.0  # seconds; courtesy limit for the Wikimedia API
MAX_ATTEMPTS = 6


def read_sample(path) -> tuple[str, set[str]]:
    """Reads the article title and its dump links from a sample file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0].removeprefix("# ")
    links = {line[2:] for line in lines if not line.startswith("#")}
    return title, links


def _get(session: requests.Session, params: dict) -> dict:
    """API request; on Wikimedia's rate limit (429) it waits as long as it is told and retries."""
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(REQUEST_DELAY)
        response = session.get(API_URL, params=params, timeout=(10, 60))
        if response.status_code == 429 and attempt < MAX_ATTEMPTS - 1:
            time.sleep(float(response.headers.get("Retry-After", 2 ** (attempt + 2))))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("buraya ulaşılmamalı")


def live_links(session: requests.Session, title: str) -> set[str]:
    """Links of the live page to existing articles in the main namespace."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "titles": title,
        "generator": "links",
        "gplnamespace": MAIN_NAMESPACE,
        "gpllimit": "max",
        "redirects": "1",
    }
    links = set()
    while True:
        data = _get(session, params)
        for page in data.get("query", {}).get("pages", []):
            if not page.get("missing") and page.get("ns") == MAIN_NAMESPACE:
                links.add(page["title"])
        if "continue" not in data:
            return links
        params.update(data["continue"])


def main(sample_dir: Path = SAMPLE_DIR) -> None:
    samples = sorted(sample_dir.glob("*.txt"))
    if not samples:
        raise SystemExit(f"Örnek bulunamadı: {sample_dir}\nÖnce: python -m data.trwiki_feasibility")

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    totals = [0, 0, 0]
    identical = 0
    for path in samples:
        title, dump = read_sample(path)
        live = live_links(session, title)
        common = dump & live
        totals = [totals[0] + len(dump), totals[1] + len(live), totals[2] + len(common)]
        identical += dump == live
        print(f"\n=== {title} ===")
        print(f"  Döküm ({DUMP_DATE}): {len(dump)}, canlı: {len(live)}, ortak: {len(common)}")
        for label, diff in (("Yalnızca dökümde", dump - live), ("Yalnızca canlıda", live - dump)):
            if diff:
                shown = ", ".join(sorted(diff)[:MAX_LISTED])
                more = f" ... (+{len(diff) - MAX_LISTED})" if len(diff) > MAX_LISTED else ""
                print(f"  {label} ({len(diff)}): {shown}{more}")
    print(f"\nToplam: {len(samples)} madde, {identical} tanesi birebir aynı; döküm {totals[0]}, canlı {totals[1]}, "
          f"ortak {totals[2]} link")


if __name__ == "__main__":
    # Usage: python -m data.compare_live [sample directory]
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else SAMPLE_DIR)
