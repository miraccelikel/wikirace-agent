"""Text features of the Turkish subgraph (Phase 3, items 3 and 4).

For every article in the subgraph the title and the lead section are extracted from
the article text dump; TF-IDF vectors for titles and intros are then computed in the
same space and stored. Embeddings live in embeddings.py. All arrays are aligned with
the subgraph's node order.
"""
import time

import numpy as np

from data.articles import iter_pages
from data.trwiki import MAIN_NAMESPACE, article_dump_path
from data.trwiki_graph import SUBGRAPH_PATH, TRWIKI_INTERIM, Subgraph
from data.wikitext import intro_text
from tfidf import TfidfMatrix, TfidfModel

TEXTS_PATH = TRWIKI_INTERIM / "texts.tsv"
TITLE_TFIDF_PATH = TRWIKI_INTERIM / "title_tfidf.npz"
INTRO_TFIDF_PATH = TRWIKI_INTERIM / "intro_tfidf.npz"
TFIDF_MODEL_PATH = TRWIKI_INTERIM / "tfidf_model.npz"


def extract_intros(sub: Subgraph) -> list[str]:
    """Lead sections of the subgraph's articles, in node order."""
    wanted = {page_id: i for i, page_id in enumerate(sub.page_ids.tolist())}
    intros: list[str | None] = [None] * len(wanted)
    found = 0
    for page in iter_pages(article_dump_path()):
        i = wanted.get(page.id)
        if i is None or page.namespace != MAIN_NAMESPACE or page.redirect is not None:
            continue
        intros[i] = intro_text(page.text)
        found += 1
        if found == len(wanted):
            break
    missing = [sub.titles[i] for i, intro in enumerate(intros) if intro is None]
    if missing:
        raise RuntimeError(f"Dökümde bulunamayan {len(missing)} madde, ör. {missing[:5]}")
    return intros


def display_title(title: str) -> str:
    return title.replace("_", " ")


def save_texts(sub: Subgraph, intros: list[str]) -> None:
    with TEXTS_PATH.open("w", encoding="utf-8") as f:
        f.write("# FORMAT: düğüm\tsayfa_no\tbaşlık\tgiriş\n")
        for i, (page_id, title, intro) in enumerate(zip(sub.page_ids.tolist(), sub.titles, intros, strict=True)):
            f.write(f"{i}\t{page_id}\t{display_title(title)}\t{intro.replace(chr(9), ' ')}\n")


def load_texts() -> tuple[list[str], list[str]]:
    """(titles, intros) in the subgraph's node order."""
    titles, intros = [], []
    with TEXTS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                _, _, title, intro = line.rstrip("\n").split("\t")
                titles.append(title)
                intros.append(intro)
    return titles, intros


def load_title_intro_tfidf() -> tuple[TfidfMatrix, TfidfMatrix]:
    return TfidfMatrix.load(TITLE_TFIDF_PATH), TfidfMatrix.load(INTRO_TFIDF_PATH)


def main() -> None:
    started = time.perf_counter()
    sub = Subgraph.load(SUBGRAPH_PATH)
    if TEXTS_PATH.exists():
        titles, intros = load_texts()
    else:
        intros = extract_intros(sub)
        save_texts(sub, intros)
        titles = [display_title(t) for t in sub.titles]
    words = np.array([len(intro.split()) for intro in intros])
    print(f"{len(intros)} madde, giriş metni boş {np.count_nonzero(words == 0)}; sözcük sayısı medyan "
          f"{np.median(words):.0f}, %5/%95 {np.percentile(words, 5):.0f}/{np.percentile(words, 95):.0f} "
          f"({time.perf_counter() - started:.0f} sn)", flush=True)
    for i in np.random.default_rng(0).choice(len(intros), 3, replace=False).tolist():
        print(f"  {titles[i]}: {intros[i][:200]}")

    # Vocabulary and IDF come from the intros; titles are mapped into the same space (Turkish lowercasing)
    model, intro_vectors = TfidfModel.fit_transform(intros, turkish=True)
    title_vectors = model.transform(titles)
    model.save(TFIDF_MODEL_PATH)
    intro_vectors.save(INTRO_TFIDF_PATH)
    title_vectors.save(TITLE_TFIDF_PATH)
    empty_titles = int(np.count_nonzero(np.diff(title_vectors.indptr) == 0))
    print(f"TF-IDF: {len(model.vocabulary)} terim; vektörü boş başlık {empty_titles} "
          f"({time.perf_counter() - started:.0f} sn)")


if __name__ == "__main__":
    main()
