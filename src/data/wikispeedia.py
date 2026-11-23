import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

from graph import Graph
from paths import INTERIM_DIR, WIKISPEEDIA_DIR
from tfidf import TfidfMatrix, TfidfModel

GRAPH_DIR = WIKISPEEDIA_DIR / "wikispeedia_paths-and-graph"
TEXT_DIR = WIKISPEEDIA_DIR / "plaintext_articles"

PROSE_LINE = re.compile(r"^   \S")  # prose lines are indented with 3 spaces
MIN_PROSE_LINE = 57

# Sizes given in the proposal and on the SNAP page
EXPECTED = {
    "madde": 4604,
    "link": 119_882,
    "tamamlanmış insan yolu": 51_318,
    "yarım kalmış insan yolu": 24_875,
}


def read_tsv(path: Path) -> Iterator[list[str]]:
    """Yields the columns of each line, skipping comments (#) and blank lines."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            yield line.rstrip("\n").split("\t")


def load_graph() -> tuple[list[str], list[tuple[str, str]]]:
    """Returns the article names and the (source, target) links.

    Names are left URL-encoded: human paths and plain-text file names use the same
    form, so it serves as the common identifier.
    """
    articles = [row[0] for row in read_tsv(GRAPH_DIR / "articles.tsv")]
    links = [(src, dst) for src, dst in read_tsv(GRAPH_DIR / "links.tsv")]
    return articles, links


def build_graph() -> tuple[Graph, list[str]]:
    """CSR graph and node id -> article name list (in articles.tsv order).

    Self-links (110 of them) are left out of the graph; going from a page to itself
    is meaningless in the game.
    """
    articles, links = load_graph()
    node_ids = {title: i for i, title in enumerate(articles)}
    sources = [node_ids[s] for s, _ in links]
    targets = [node_ids[d] for _, d in links]
    return Graph.from_edges(len(articles), sources, targets), articles


def display_title(article: str) -> str:
    """Readable title of a URL-encoded article name: '%C3%85land' -> 'Åland', 'Tide_pool' -> 'Tide pool'."""
    return unquote(article).replace("_", " ")


def read_text(article: str) -> str:
    return (TEXT_DIR / f"{article}.txt").read_text(encoding="utf-8", errors="replace")


def _prose(block: str) -> str:
    """Prose lines at the start of a block (indented with 3 spaces); infoboxes and tables are skipped."""
    lines = []
    for line in block.split("\n"):
        if PROSE_LINE.match(line):
            lines.append(line.strip())
        elif lines:
            break
    # Infobox lines are short; wrapped prose has at least one long line
    return " ".join(lines) if lines and max(len(line) for line in lines) >= MIN_PROSE_LINE else ""


def extract_intro(text: str) -> str:
    """Lead section of a plain-text article: the prose paragraphs before the first section heading.

    File layout: '#copyright', the title, a '2007 Schools Wikipedia Selection...' line,
    the indented infobox and image captions, then paragraphs indented with 3 spaces;
    section headings are single unindented lines. If the lead has no prose (e.g. only
    a list), the article's first prose paragraph is used.
    """
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    header_end = next(
        (i + 1 for i, b in enumerate(blocks[:5]) if b.lstrip().startswith("2007 Schools Wikipedia Selection")), 0
    )
    lead, first_paragraph, in_lead = [], "", True
    for block in blocks[header_end:]:
        if "\n" not in block.strip("\n") and not block[0].isspace():  # section heading
            in_lead = False
            continue
        paragraph = _prose(block)
        if paragraph and in_lead:
            lead.append(paragraph)
        if paragraph and not first_paragraph:
            first_paragraph = paragraph
    return " ".join(lead) or first_paragraph


def load_title_intro_tfidf(articles: list[str]) -> tuple[TfidfMatrix, TfidfMatrix]:
    """Separate TF-IDF vectors for titles and intro texts, in the same space.

    Vocabulary and IDF are learned from the intro texts; titles are transformed with the
    same model, so a candidate's title can be compared with the target's intro.
    """
    model, intros = TfidfModel.fit_transform(extract_intro(read_text(a)) for a in articles)
    titles = model.transform(display_title(a) for a in articles)
    return titles, intros


def load_full_text_tfidf(articles: list[str]) -> TfidfMatrix:
    """TF-IDF of the full article text (for comparison with West and Leskovec's similarity agent).

    Read from disk after the first computation.
    """
    cache = INTERIM_DIR / "wikispeedia_fulltext_tfidf.npz"
    if cache.exists():
        matrix = TfidfMatrix.load(cache)
        if matrix.n_rows == len(articles):
            return matrix
    _, matrix = TfidfModel.fit_transform(read_text(a) for a in articles)
    cache.parent.mkdir(parents=True, exist_ok=True)
    matrix.save(cache)
    return matrix


def load_human_paths() -> list[list[str]]:
    """Finished human paths; back clicks appear in the path as '<'."""
    return [row[3].split(";") for row in read_tsv(GRAPH_DIR / "paths_finished.tsv")]


def read_distance_matrix() -> Iterator[str]:
    """The dataset's shortest path matrix; character j of row i is the distance from i to j ('_': no path)."""
    with (GRAPH_DIR / "shortest-path-distance-matrix.txt").open(encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#") and line.strip():
                yield line.strip()


def main() -> None:
    if not GRAPH_DIR.exists():
        raise SystemExit(f"Klasör yok: {GRAPH_DIR}\nÖnce: python -m data.extract")

    articles, links = load_graph()
    article_set = set(articles)
    found = {
        "madde": len(articles),
        "link": len(links),
        "tamamlanmış insan yolu": sum(1 for _ in read_tsv(GRAPH_DIR / "paths_finished.tsv")),
        "yarım kalmış insan yolu": sum(1 for _ in read_tsv(GRAPH_DIR / "paths_unfinished.tsv")),
    }

    ok = True
    for name, expected in EXPECTED.items():
        match = found[name] == expected
        ok &= match
        print(f"{name:<24} {found[name]:>7}  (beklenen {expected}) {'tamam' if match else 'FARKLI'}")

    # Structural checks: every link must connect two known articles, with no duplicates
    unknown = sum(1 for s, d in links if s not in article_set or d not in article_set)
    duplicates = len(links) - len(set(links))
    self_loops = sum(1 for s, d in links if s == d)
    ok &= unknown == 0 and duplicates == 0 and len(article_set) == len(articles)

    out_degree = Counter(s for s, _ in links)
    in_degree = Counter(d for _, d in links)
    print(f"\nBilinmeyen maddeye değen link: {unknown}")
    print(f"Tekrar eden link: {duplicates}, kendine link: {self_loops}")
    print(f"Ortalama çıkış derecesi: {len(links) / len(articles):.1f}")
    print(f"Hiç linki olmayan madde: {sum(1 for a in articles if out_degree[a] == 0)}")
    print(f"Hiç link almayan madde: {sum(1 for a in articles if in_degree[a] == 0)}")

    if not ok:
        raise SystemExit("\nWikispeedia grafı beklenen biçimde yüklenmedi.")
    print("\nWikispeedia grafı yüklendi.")


if __name__ == "__main__":
    main()
