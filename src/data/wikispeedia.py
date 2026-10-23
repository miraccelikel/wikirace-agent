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

PROSE_LINE = re.compile(r"^   \S")  # düzyazı satırları 3 boşlukla girintilidir
MIN_PROSE_LINE = 57

# Öneri belgesinde ve SNAP sayfasında verilen boyutlar
EXPECTED = {
    "madde": 4604,
    "link": 119_882,
    "tamamlanmış insan yolu": 51_318,
    "yarım kalmış insan yolu": 24_875,
}


def read_tsv(path: Path) -> Iterator[list[str]]:
    """Açıklama (#) ve boş satırları atlayarak her satırın sütunlarını verir."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            yield line.rstrip("\n").split("\t")


def load_graph() -> tuple[list[str], list[tuple[str, str]]]:
    """Madde adlarını ve (kaynak, hedef) linklerini döndürür.

    Adlar URL kodlu bırakılır: insan yolları ve düz metin dosyalarının adları
    da aynı biçimde olduğu için ortak kimlik olarak bu biçim kullanılır.
    """
    articles = [row[0] for row in read_tsv(GRAPH_DIR / "articles.tsv")]
    links = [(src, dst) for src, dst in read_tsv(GRAPH_DIR / "links.tsv")]
    return articles, links


def build_graph() -> tuple[Graph, list[str]]:
    """CSR graf ve düğüm no -> madde adı listesi (articles.tsv sırasıyla).

    Kendine linkler (110 tane) grafa alınmaz; bir sayfadan kendisine gitmek
    oyunda anlamsızdır.
    """
    articles, links = load_graph()
    node_ids = {title: i for i, title in enumerate(articles)}
    sources = [node_ids[s] for s, _ in links]
    targets = [node_ids[d] for _, d in links]
    return Graph.from_edges(len(articles), sources, targets), articles


def display_title(article: str) -> str:
    """URL kodlu madde adının okunur başlığı: '%C3%85land' -> 'Åland', 'Tide_pool' -> 'Tide pool'."""
    return unquote(article).replace("_", " ")


def read_text(article: str) -> str:
    return (TEXT_DIR / f"{article}.txt").read_text(encoding="utf-8", errors="replace")


def _prose(block: str) -> str:
    """Bloğun başındaki düzyazı satırları (3 boşlukla girintili); bilgi kutusu ve tablolar atlanır."""
    lines = []
    for line in block.split("\n"):
        if PROSE_LINE.match(line):
            lines.append(line.strip())
        elif lines:
            break
    # Bilgi kutusu satırları kısadır; sarılmış düzyazıda en az bir uzun satır bulunur
    return " ".join(lines) if lines and max(len(line) for line in lines) >= MIN_PROSE_LINE else ""


def extract_intro(text: str) -> str:
    """Düz metin maddenin giriş bölümü: ilk bölüm başlığından önceki düzyazı paragrafları.

    Dosya yapısı: '#copyright', başlık, '2007 Schools Wikipedia Selection...'
    satırı, girintili bilgi kutusu ve resim altları, 3 boşlukla girintili
    paragraflar; bölüm başlıkları girintisiz tek satırdır. Giriş bölümünde
    düzyazı yoksa (ör. yalnızca liste) maddenin ilk düzyazı paragrafı alınır.
    """
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    header_end = next(
        (i + 1 for i, b in enumerate(blocks[:5]) if b.lstrip().startswith("2007 Schools Wikipedia Selection")), 0
    )
    lead, first_paragraph, in_lead = [], "", True
    for block in blocks[header_end:]:
        if "\n" not in block.strip("\n") and not block[0].isspace():  # bölüm başlığı
            in_lead = False
            continue
        paragraph = _prose(block)
        if paragraph and in_lead:
            lead.append(paragraph)
        if paragraph and not first_paragraph:
            first_paragraph = paragraph
    return " ".join(lead) or first_paragraph


def load_title_intro_tfidf(articles: list[str]) -> tuple[TfidfMatrix, TfidfMatrix]:
    """Başlık ve giriş metni için ayrı TF-IDF vektörleri, aynı uzayda.

    Sözlük ve IDF giriş metinlerinden öğrenilir; başlıklar aynı modelle
    dönüştürülür, böylece bir adayın başlığı hedefin girişiyle karşılaştırılabilir.
    """
    model, intros = TfidfModel.fit_transform(extract_intro(read_text(a)) for a in articles)
    titles = model.transform(display_title(a) for a in articles)
    return titles, intros


def load_full_text_tfidf(articles: list[str]) -> TfidfMatrix:
    """Madde metninin tamamından TF-IDF (West ve Leskovec'in benzerlik ajanıyla karşılaştırma için).

    İlk hesaplamadan sonra diskten okunur.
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
    """Tamamlanmış insan yolları; geri tıklamalar '<' olarak yoldadır."""
    return [row[3].split(";") for row in read_tsv(GRAPH_DIR / "paths_finished.tsv")]


def read_distance_matrix() -> Iterator[str]:
    """Veri setindeki en kısa yol matrisi; i. satırın j. karakteri i'den j'ye uzaklık ('_': yol yok)."""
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

    # Yapısal kontroller: her link bilinen iki maddeyi bağlamalı, tekrar olmamalı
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
