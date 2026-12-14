"""Measure paired HTTP response body sizes and elapsed times on the Phase 3 sample."""
import gzip
import json
import time
from urllib.parse import quote

import numpy as np
import requests

from data.compare_live import REQUEST_DELAY, read_sample
from data.download import USER_AGENT
from data.trwiki_samples import SAMPLE_DIR


def measure(session, title, kind):
    path = "wiki/" if kind == "page" else "api/rest_v1/page/summary/"
    url = "https://tr.wikipedia.org/" + path + quote(title.replace(" ", "_"), safe="")
    time.sleep(REQUEST_DELAY)
    started = time.perf_counter()
    with session.get(url, timeout=(10, 30), stream=True) as response:
        payload = response.raw.read(decode_content=False)
        elapsed = 1000 * (time.perf_counter() - started)
        response.raise_for_status()
        expected = "text/html" if kind == "page" else "application/json"
        if not response.headers.get("Content-Type", "").startswith(expected):
            raise ValueError("Unexpected content type")
        if not payload:
            raise ValueError("Empty response")
        body = gzip.decompress(payload) if response.headers.get("Content-Encoding") == "gzip" else payload
        if kind == "summary" and not json.loads(body).get("extract"):
            raise ValueError("Empty extract")
        if response.history:
            raise ValueError("Redirected request")
        return len(payload), elapsed


def main():
    samples = sorted(SAMPLE_DIR.glob("*.txt"))
    if not samples:
        raise SystemExit("Run python -m data.trwiki_samples first.")
    rows = []
    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        for i, sample in enumerate(samples):
            title, _ = read_sample(sample)
            order = ("page", "summary") if i % 2 else ("summary", "page")
            try:
                pair = {kind: measure(session, title, kind) for kind in order}
            except (requests.RequestException, ValueError) as error:
                print(f"Skipped {sample.stem}: {error}", flush=True)
                if isinstance(error, requests.HTTPError) and error.response.status_code == 429:
                    break
                continue
            rows.append([*pair["summary"], *pair["page"]])
            print(f"{sample.stem} summary and page (bytes, ms): {rows[-1]}", flush=True)
    if not rows:
        raise SystemExit("No complete pairs.")
    values = np.array(rows)
    print(f"Complete pairs: {len(rows)}/{len(samples)}")
    for i, unit in enumerate(("bytes", "ms")):
        summary, page = values[:, i], values[:, i + 2]
        print(f"{unit}: medians={np.median(summary):.2f}/{np.median(page):.2f}, "
              f"ratio of totals={summary.sum() / page.sum():.5f}, "
              f"paired quartiles={np.percentile(summary / page, [25, 50, 75])}")


if __name__ == "__main__":
    main()
