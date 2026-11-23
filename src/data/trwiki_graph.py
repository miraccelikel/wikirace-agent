"""Turkish Wikipedia link graph (Phase 3, items 1 and 2).

Builds the full link graph of main-namespace articles from the dump tables (redirects
are resolved to their targets; red links and other namespaces are dropped). It then
selects the most viewed articles and stores the largest strongly connected component
of the links between them as the working subgraph, so that every game has a solution.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.sqldump import iter_int_chunks, iter_rows
from data.trwiki import DUMP_DATE, MAIN_NAMESPACE, REQUIRED_COLUMNS, dump_path
from graph import Graph
from paths import INTERIM_DIR

TRWIKI_INTERIM = INTERIM_DIR / "trwiki" / DUMP_DATE
SUBGRAPH_PATH = TRWIKI_INTERIM / "subgraph.npz"
MAX_REDIRECT_HOPS = 5  # upper bound for double redirects (A -> B -> C)
N_TOP = 30_000  # plan: the 20–30k most read articles; their largest strongly connected component is smaller
# The main page is in the main namespace but is not a content article; it would be an artificial shortcut
EXCLUDED_TITLES = {"Anasayfa"}


def load_pages(path: Path) -> tuple[dict[str, int], set[int]]:
    """Title -> page id mapping for the main namespace, and the redirect pages."""
    title_to_id = {}
    redirect_ids = set()
    for page_id, namespace, title, is_redirect in iter_rows(path, REQUIRED_COLUMNS["page"]):
        if namespace != MAIN_NAMESPACE:
            continue
        title_to_id[title] = page_id
        if is_redirect:
            redirect_ids.add(page_id)
    return title_to_id, redirect_ids


def load_redirects(path: Path, title_to_id: dict[str, int], redirect_ids: set[int]) -> dict[int, int]:
    """Redirect page id -> id of the article it finally reaches.

    Redirects to another namespace, another wiki or a non-existent page, and redirect
    loops, count as unresolvable.
    """
    targets = {}
    for rd_from, namespace, title, interwiki in iter_rows(path, REQUIRED_COLUMNS["redirect"]):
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
    path: Path, title_to_id: dict[str, int], redirect_ids: set[int], redirects: dict[int, int]
) -> np.ndarray:
    """Link target id -> article id array.

    -1: outside the main namespace, red link (no page) or unresolvable redirect.
    A link to a redirect is attached to the article the redirect reaches.
    """
    lt_ids, article_ids = [], []
    for lt_id, namespace, title in iter_rows(path, REQUIRED_COLUMNS["linktarget"]):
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


def load_edges(path: Path, lt_to_article: np.ndarray, is_article: np.ndarray) -> np.ndarray:
    """Article-to-article links, one (source, target) per row.

    Duplicates (links to the same article through different redirects) and
    self-links are dropped.
    """
    chunks = []
    for rows in iter_int_chunks(path, REQUIRED_COLUMNS["pagelinks"]):
        source, source_ns, target = rows.T
        keep = (source_ns == MAIN_NAMESPACE) & (source < len(is_article)) & (target < len(lt_to_article))
        source, target = source[keep], lt_to_article[target[keep]]
        keep = is_article[source] & (target >= 0) & (source != target)
        # each (source, target) pair is packed into one number; np.unique drops duplicates
        chunks.append((source[keep] << 32) | target[keep])

    keys = np.unique(np.concatenate(chunks))
    return np.column_stack((keys >> 32, keys & 0xFFFFFFFF))


@dataclass
class FullGraph:
    """All articles in the main namespace; nodes are referred to by page id."""

    article_ids: np.ndarray  # sorted article page ids
    titles: list[str]  # in article_ids order, with underscores
    edges: np.ndarray  # (source page id, target page id)
    redirect_from: np.ndarray  # redirect page id
    redirect_to: np.ndarray  # page id of the article it reaches

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, article_ids=self.article_ids, titles=np.array(self.titles), edges=self.edges,
            redirect_from=self.redirect_from, redirect_to=self.redirect_to,
        )

    @classmethod
    def load(cls, path: Path) -> "FullGraph":
        with np.load(path) as f:
            return cls(f["article_ids"], f["titles"].tolist(), f["edges"], f["redirect_from"], f["redirect_to"])


def build_full_graph(table_path=dump_path, cache: Path | None = TRWIKI_INTERIM / "full_graph.npz") -> FullGraph:
    """Full graph from the dump tables; read from disk after the first build (a few minutes)."""
    if cache is not None and cache.exists():
        return FullGraph.load(cache)

    title_to_id, redirect_ids = load_pages(table_path("page"))
    redirects = load_redirects(table_path("redirect"), title_to_id, redirect_ids)
    lt_to_article = load_linktargets(table_path("linktarget"), title_to_id, redirect_ids, redirects)
    article_ids = np.array(sorted(set(title_to_id.values()) - redirect_ids), dtype=np.int64)
    is_article = np.zeros(max(title_to_id.values()) + 1, dtype=bool)
    is_article[article_ids] = True
    edges = load_edges(table_path("pagelinks"), lt_to_article, is_article)

    id_to_title = {page_id: title for title, page_id in title_to_id.items() if page_id not in redirect_ids}
    full = FullGraph(
        article_ids,
        [id_to_title[i] for i in article_ids.tolist()],
        edges,
        np.array(list(redirects), dtype=np.int64),
        np.array(list(redirects.values()), dtype=np.int64),
    )
    if cache is not None:
        full.save(cache)
    return full


@dataclass
class Subgraph:
    """Working subgraph: node i is the article with page id page_ids[i]."""

    graph: Graph
    page_ids: np.ndarray
    titles: list[str]
    views: np.ndarray  # view counts used for the selection

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, indptr=self.graph.indptr, indices=self.graph.indices, page_ids=self.page_ids,
            titles=np.array(self.titles), views=self.views,
        )

    @classmethod
    def load(cls, path: Path) -> "Subgraph":
        with np.load(path) as f:
            return cls(Graph(f["indptr"], f["indices"]), f["page_ids"], f["titles"].tolist(), f["views"])


def article_views(full: FullGraph, page_views: dict[int, int]) -> dict[int, int]:
    """Converts served page id -> views into article page id -> views.

    In the pageview data redirects are already recorded under the target article's id;
    redirect pages opened directly are added to their targets too. Pages that are not
    articles (other namespaces, deleted pages) are dropped.
    """
    is_article = set(full.article_ids.tolist())
    redirect_to = dict(zip(full.redirect_from.tolist(), full.redirect_to.tolist(), strict=True))
    views: dict[int, int] = {}
    for page_id, count in page_views.items():
        article = page_id if page_id in is_article else redirect_to.get(page_id)
        if article is not None:
            views[article] = views.get(article, 0) + count
    return views


def select_subgraph(full: FullGraph, views: dict[int, int], n_top: int = N_TOP) -> Subgraph:
    """The n_top most viewed articles and the largest strongly connected component of their links.

    views: article page id -> views (including views of redirects).
    Ties go to the smaller page id; the selection is the same on every run.
    """
    counts = np.array([views.get(i, 0) for i in full.article_ids.tolist()], dtype=np.int64)
    counts[[t in EXCLUDED_TITLES for t in full.titles]] = -1
    order = np.lexsort((full.article_ids, -counts))[:n_top]
    chosen = np.sort(order)  # positions in article_ids; stays sorted by page id

    position = np.full(int(full.article_ids.max()) + 1, -1, dtype=np.int64)
    position[full.article_ids[chosen]] = np.arange(len(chosen))
    source, target = position[full.edges[:, 0]], position[full.edges[:, 1]]
    keep = (source >= 0) & (target >= 0)
    induced = Graph.from_edges(len(chosen), source[keep], target[keep])

    core = induced.largest_scc()
    remap = np.full(len(chosen), -1, dtype=np.int64)
    remap[core] = np.arange(len(core))
    sources = np.repeat(np.arange(induced.n_nodes), induced.out_degree())
    s, t = remap[sources], remap[induced.indices]
    keep = (s >= 0) & (t >= 0)
    nodes = chosen[core]
    return Subgraph(
        Graph.from_edges(len(core), s[keep], t[keep]),
        full.article_ids[nodes],
        [full.titles[i] for i in nodes.tolist()],
        counts[nodes],
    )


def main() -> None:
    from data import pageviews

    started = time.perf_counter()
    full = build_full_graph()
    print(f"Tam graf: {len(full.article_ids)} madde, {len(full.edges)} link, "
          f"{len(full.redirect_from)} çözülmüş yönlendirme ({time.perf_counter() - started:.0f} sn)", flush=True)

    views = article_views(full, pageviews.views_by_page())
    sub = select_subgraph(full, views)
    sub.save(SUBGRAPH_PATH)
    degree = sub.graph.out_degree()
    print(f"Alt graf: en çok okunan {N_TOP} madde -> en büyük güçlü bağlı bileşen {sub.graph.n_nodes} madde, "
          f"{sub.graph.n_edges} link (madde başına ortalama {degree.mean():.1f}, medyan {np.median(degree):.0f})")
    print(f"Görüntülenme: en çok {sub.views.max():,}, en az {sub.views.min():,}")
    top = np.argsort(-sub.views)[:10]
    print("En çok okunan 10: " + ", ".join(sub.titles[i] for i in top))
    in_degree = np.bincount(sub.graph.indices, minlength=sub.graph.n_nodes)
    hubs = np.argsort(-in_degree)[:10]
    print("En çok link alan 10: " + ", ".join(f"{sub.titles[i]} ({in_degree[i]})" for i in hubs))
    print(f"Yazıldı: {SUBGRAPH_PATH}")


if __name__ == "__main__":
    main()
