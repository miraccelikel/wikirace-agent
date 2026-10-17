"""Fizibilite denemesi (Geliştirme Planı, 1. aşama, 4. madde).

Türkçe dökümden ana ad alanındaki maddelerin link grafını kurar, en çok link
alan 1.000 maddeden küçük bir alt graf çıkarır ve birkaç örnek maddenin
linklerini canlı sayfayla elle karşılaştırmak için dosyaya yazar.

Popülerliğe (pageview) göre seçim 3. aşamanın işidir; burada amaç yalnızca
dökümden doğru bir graf çıkarılabildiğini göstermektir.
"""
import random
import time
from urllib.parse import quote

import numpy as np

from wikirace.data.sqldump import iter_int_chunks, iter_rows
from wikirace.data.trwiki import DUMP_DATE, MAIN_NAMESPACE, REQUIRED_COLUMNS, dump_path, missing_dumps
from wikirace.paths import DATA_DIR, INTERIM_DIR

OUT_DIR = INTERIM_DIR / "trwiki_feasibility"
SUBGRAPH_SIZE = 1000
N_SAMPLES = 5            # canlı sayfayla elle karşılaştırılacak madde sayısı
SEED = 42
MAX_REDIRECT_HOPS = 5    # çift yönlendirmeler (A -> B -> C) için üst sınır


def load_pages() -> tuple[dict[str, int], set[int]]:
    """Ana ad alanı için başlık -> sayfa no eşlemesi ve yönlendirme sayfaları."""
    title_to_id = {}
    redirect_ids = set()
    for page_id, namespace, title, is_redirect in iter_rows(dump_path("page"), REQUIRED_COLUMNS["page"]):
        if namespace != MAIN_NAMESPACE:
            continue
        title_to_id[title] = page_id
        if is_redirect:
            redirect_ids.add(page_id)
    return title_to_id, redirect_ids


def load_redirects(title_to_id: dict[str, int], redirect_ids: set[int]) -> dict[int, int]:
    """Yönlendirme sayfası no -> sonunda varılan madde no.

    Başka ad alanına, başka bir vikiye ya da var olmayan sayfaya giden ve
    döngüye giren yönlendirmeler çözülemez sayılır.
    """
    targets = {}
    for rd_from, namespace, title, interwiki in iter_rows(dump_path("redirect"), REQUIRED_COLUMNS["redirect"]):
        if rd_from in redirect_ids and namespace == MAIN_NAMESPACE and not interwiki:
            target = title_to_id.get(title)
            if target is not None:
                targets[rd_from] = target

    resolved = {}
    for source, target in targets.items():
        for _ in range(MAX_REDIRECT_HOPS):
            if target not in redirect_ids:
                resolved[source] = target
                break
            target = targets.get(target)
            if target is None:
                break
    return resolved


def load_linktargets(
    title_to_id: dict[str, int], redirect_ids: set[int], redirects: dict[int, int]
) -> np.ndarray:
    """Link hedefi no -> madde no dizisi.

    -1: ana ad alanı dışı, kırmızı link (sayfa yok) ya da çözülemeyen yönlendirme.
    Yönlendirmeye giden link, yönlendirmenin vardığı maddeye bağlanır.
    """
    lt_ids, article_ids = [], []
    for lt_id, namespace, title in iter_rows(dump_path("linktarget"), REQUIRED_COLUMNS["linktarget"]):
        if namespace != MAIN_NAMESPACE:
            continue
        page_id = title_to_id.get(title)
        if page_id is not None and page_id in redirect_ids:
            page_id = redirects.get(page_id)
        if page_id is not None:
            lt_ids.append(lt_id)
            article_ids.append(page_id)

    lt_to_article = np.full(max(lt_ids) + 1, -1, dtype=np.int64)
    lt_to_article[lt_ids] = article_ids
    return lt_to_article


def load_edges(lt_to_article: np.ndarray, is_article: np.ndarray) -> np.ndarray:
    """Maddeden maddeye linkler, her satır (kaynak, hedef).

    Tekrarlar (aynı maddeye farklı yönlendirmelerle verilen linkler) ve
    kendine linkler atılır.
    """
    chunks = []
    for rows in iter_int_chunks(dump_path("pagelinks"), REQUIRED_COLUMNS["pagelinks"]):
        source, source_ns, target = rows.T
        keep = (source_ns == MAIN_NAMESPACE) & (source < len(is_article)) & (target < len(lt_to_article))
        source, target = source[keep], lt_to_article[target[keep]]
        keep = is_article[source] & (target >= 0) & (source != target)
        # (kaynak, hedef) çifti tek bir sayıya paketlenir; tekrarları np.unique atar
        chunks.append((source[keep] << 32) | target[keep])

    keys = np.unique(np.concatenate(chunks))
    return np.column_stack((keys >> 32, keys & 0xFFFFFFFF))


def main() -> None:
    missing = missing_dumps()
    if missing:
        listed = "\n".join(f"  {p}" for p in missing)
        raise SystemExit(f"Eksik döküm dosyaları:\n{listed}\nÖnce: python -m wikirace.data.download trwiki")

    start = time.perf_counter()

    def step(message: str) -> None:
        print(f"[{time.perf_counter() - start:5.0f} sn] {message}", flush=True)

    # 1. Tam graf: ana ad alanındaki maddeler ve aralarındaki linkler
    title_to_id, redirect_ids = load_pages()
    article_ids = np.array(sorted(set(title_to_id.values()) - redirect_ids))
    id_to_title = {page_id: title for title, page_id in title_to_id.items() if page_id not in redirect_ids}
    step(f"Sayfalar: {len(article_ids)} madde, {len(redirect_ids)} yönlendirme (ana ad alanı)")

    redirects = load_redirects(title_to_id, redirect_ids)
    step(f"Yönlendirmeler: {len(redirects)} / {len(redirect_ids)} tanesi bir maddeye çözüldü")

    lt_to_article = load_linktargets(title_to_id, redirect_ids, redirects)
    step(f"Link hedefleri: {np.count_nonzero(lt_to_article >= 0)} tanesi bir maddeye çözüldü")

    is_article = np.zeros(max(title_to_id.values()) + 1, dtype=bool)
    is_article[article_ids] = True
    edges = load_edges(lt_to_article, is_article)
    step(f"Linkler: {len(edges)} (madde başına ortalama {len(edges) / len(article_ids):.1f})")

    # 2. En çok link alan maddelerden alt graf; eşitlikte sayfa no küçük olan önce gelir
    in_degree = np.bincount(edges[:, 1], minlength=len(is_article))
    selected = np.argsort(-in_degree, kind="stable")[:SUBGRAPH_SIZE]
    in_subgraph = np.zeros(len(is_article), dtype=bool)
    in_subgraph[selected] = True
    sub_edges = edges[in_subgraph[edges[:, 0]] & in_subgraph[edges[:, 1]]]
    sub_out = np.bincount(sub_edges[:, 0], minlength=len(is_article))[selected]
    sub_in = np.bincount(sub_edges[:, 1], minlength=len(is_article))[selected]
    step(
        f"Alt graf: {len(selected)} madde, {len(sub_edges)} link; alt graf içinde "
        f"hiç linki olmayan {np.count_nonzero(sub_out == 0)}, hiç link almayan {np.count_nonzero(sub_in == 0)} madde"
    )
    print("  En çok link alan 10 madde: " + ", ".join(
        f"{id_to_title[i]} ({in_degree[i]})" for i in selected[:10]
    ))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "articles.tsv").open("w", encoding="utf-8") as f:
        f.write(f"# trwiki-{DUMP_DATE}, en çok link alan {len(selected)} madde\n")
        f.write("# FORMAT: sayfa_no\tbaşlık\ttam graftaki gelen link sayısı\n")
        for i in selected:
            f.write(f"{i}\t{id_to_title[i]}\t{in_degree[i]}\n")
    with (OUT_DIR / "links.tsv").open("w", encoding="utf-8") as f:
        f.write(f"# trwiki-{DUMP_DATE}, alt graf içindeki linkler\n")
        f.write("# FORMAT: kaynak\thedef\n")
        for source, target in sub_edges:
            f.write(f"{id_to_title[source]}\t{id_to_title[target]}\n")
    step(f"Alt graf yazıldı: {OUT_DIR.relative_to(DATA_DIR)}")

    # 3. Canlı sayfayla elle karşılaştırma için örnek maddeler
    sample_dir = OUT_DIR / "samples"
    sample_dir.mkdir(exist_ok=True)
    samples = random.Random(SEED).sample(sorted(selected.tolist()), N_SAMPLES)
    print("\nElle karşılaştırılacak maddeler:")
    for page_id in samples:
        title = id_to_title[page_id]
        targets = sorted(edges[edges[:, 0] == page_id, 1], key=lambda t: id_to_title[t])
        url = f"https://tr.wikipedia.org/wiki/{quote(title)}"
        path = sample_dir / f"{page_id}.txt"
        with path.open("w", encoding="utf-8") as f:
            f.write(f"# {title.replace('_', ' ')}\n# Canlı sayfa: {url}\n")
            f.write(f"# Döküm {DUMP_DATE}: {len(targets)} link (ana ad alanı, yönlendirmeler çözülmüş)\n")
            f.write("# * işaretli linkler alt grafta da var\n")
            for t in targets:
                f.write(f"{'*' if in_subgraph[t] else ' '} {id_to_title[t].replace('_', ' ')}\n")
        print(f"  {title.replace('_', ' ')}: {len(targets)} link -> {path.relative_to(DATA_DIR)}")
        print(f"    {url}")

    print(
        "\nKarşılaştırırken beklenen farklar: döküm tarihinden sonraki düzenlemeler, "
        "kırmızı linkler (dökümde yok), gezinme kutusu ve şablonlardan gelen linkler "
        "(dökümde var; oyun kuralı 'sayfadaki tüm linkler'), yönlendirmeye giden linkler "
        "(dökümde vardığı maddenin adıyla)."
    )


if __name__ == "__main__":
    main()
