"""Örnek maddelerin dökümdeki linklerini canlı Türkçe Vikipedi ile karşılaştırır.

trwiki_feasibility.py'nin yazdığı samples/*.txt dosyalarını okur ve her madde
için Wikimedia API'sinden güncel linkleri alır. API'de de yönlendirmeler
çözülür ve var olmayan sayfalar (kırmızı linkler) atılır; böylece iki taraf
aynı kurallarla karşılaştırılır. Farklar elle incelenmek üzere listelenir.
"""
import requests

from wikirace.data.download import USER_AGENT
from wikirace.data.trwiki import DUMP_DATE, MAIN_NAMESPACE
from wikirace.paths import INTERIM_DIR

SAMPLE_DIR = INTERIM_DIR / "trwiki_feasibility" / "samples"
API_URL = "https://tr.wikipedia.org/w/api.php"
MAX_LISTED = 15   # her yönde gösterilecek en fazla fark


def read_sample(path) -> tuple[str, set[str]]:
    """Örnek dosyasından madde başlığını ve dökümdeki linkleri okur."""
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0].removeprefix("# ")
    links = {line[2:] for line in lines if not line.startswith("#")}
    return title, links


def live_links(session: requests.Session, title: str) -> set[str]:
    """Canlı sayfanın ana ad alanındaki, var olan maddelere giden linkleri."""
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
        response = session.get(API_URL, params=params, timeout=(10, 60))
        response.raise_for_status()
        data = response.json()
        for page in data.get("query", {}).get("pages", []):
            if not page.get("missing") and page.get("ns") == MAIN_NAMESPACE:
                links.add(page["title"])
        if "continue" not in data:
            return links
        params.update(data["continue"])


def main() -> None:
    samples = sorted(SAMPLE_DIR.glob("*.txt"))
    if not samples:
        raise SystemExit(f"Örnek bulunamadı: {SAMPLE_DIR}\nÖnce: python -m wikirace.data.trwiki_feasibility")

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for path in samples:
        title, dump = read_sample(path)
        live = live_links(session, title)
        common = dump & live
        print(f"\n=== {title} ===")
        print(f"  Döküm ({DUMP_DATE}): {len(dump)}, canlı: {len(live)}, ortak: {len(common)}")
        for label, diff in (("Yalnızca dökümde", dump - live), ("Yalnızca canlıda", live - dump)):
            if diff:
                shown = ", ".join(sorted(diff)[:MAX_LISTED])
                more = f" ... (+{len(diff) - MAX_LISTED})" if len(diff) > MAX_LISTED else ""
                print(f"  {label} ({len(diff)}): {shown}{more}")


if __name__ == "__main__":
    main()
