"""Feasibility check (development plan, Phase 1, item 4).

Builds the link graph of main-namespace articles from the Turkish dump, extracts a
small subgraph of the 1,000 most linked articles and writes the links of a few sample
articles to files for manual comparison with the live pages.

Selection by popularity (pageviews) is Phase 3's job; the only goal here is to show
that a correct graph can be built from the dump.
"""
import random
import time
from urllib.parse import quote

import numpy as np

from data.trwiki import DUMP_DATE, dump_path, missing_dumps
from data.trwiki_graph import load_edges, load_linktargets, load_pages, load_redirects
from paths import DATA_DIR, INTERIM_DIR

OUT_DIR = INTERIM_DIR / "trwiki_feasibility"
SUBGRAPH_SIZE = 1000
N_SAMPLES = 5            # number of articles to compare manually with the live page
SEED = 42


def main() -> None:
    missing = missing_dumps()
    if missing:
        listed = "\n".join(f"  {p}" for p in missing)
        raise SystemExit(f"Eksik döküm dosyaları:\n{listed}\nÖnce: python -m data.download trwiki")

    start = time.perf_counter()

    def step(message: str) -> None:
        print(f"[{time.perf_counter() - start:5.0f} sn] {message}", flush=True)

    # 1. Full graph: main-namespace articles and the links between them
    title_to_id, redirect_ids = load_pages(dump_path("page"))
    article_ids = np.array(sorted(set(title_to_id.values()) - redirect_ids))
    id_to_title = {page_id: title for title, page_id in title_to_id.items() if page_id not in redirect_ids}
    step(f"Sayfalar: {len(article_ids)} madde, {len(redirect_ids)} yönlendirme (ana ad alanı)")

    redirects = load_redirects(dump_path("redirect"), title_to_id, redirect_ids)
    step(f"Yönlendirmeler: {len(redirects)} / {len(redirect_ids)} tanesi bir maddeye çözüldü")

    lt_to_article = load_linktargets(dump_path("linktarget"), title_to_id, redirect_ids, redirects)
    step(f"Link hedefleri: {np.count_nonzero(lt_to_article >= 0)} tanesi bir maddeye çözüldü")

    is_article = np.zeros(max(title_to_id.values()) + 1, dtype=bool)
    is_article[article_ids] = True
    edges = load_edges(dump_path("pagelinks"), lt_to_article, is_article)
    step(f"Linkler: {len(edges)} (madde başına ortalama {len(edges) / len(article_ids):.1f})")

    # 2. Subgraph of the most linked articles; ties go to the smaller page id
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

    # 3. Sample articles for manual comparison with the live page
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
