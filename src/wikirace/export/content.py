"""Article text export: every section's plain text with its link spans, parsed from the local dump.

The parser is nav_text_index's (imported, unchanged), so the text and the prose links are exactly those of the
session-10 index; the index itself keeps only link-bearing sentences and no character spans, which is why the dump is
read again. A prose link is clickable only when it is a graph edge of the page; other article links stay grey. Graph
links that do not appear in the visible text are listed apart with the kind of place their source was found in
(template, table, reference, caption) or as unknown when the edge comes only from template expansion.

Page record: {"s": [[level, heading, text, breaks, [[start, end, node], ...]], ...], "x": [[node, kind], ...]}
where node is -1 for a link that cannot be clicked and kind is one of OTHER_KINDS' indices.
"""
import time
from pathlib import Path

import numpy as np

from wikirace.export.io import gz, json_bytes, write_atomic, write_meta

PAGES_PER_SHARD = 32
OTHER_KINDS = ("unknown", "template", "table", "ref", "caption")


def shard_of(node: int) -> int:
    return node // PAGES_PER_SHARD


def page_record(node: int, sections, resolve, neighbors: np.ndarray) -> tuple[dict, int]:
    """(record, resolved prose links). neighbors: the page's sorted graph out-links."""
    edges = set(int(v) for v in neighbors.tolist())
    visible: set[int] = set()
    found: dict[int, int] = {}  # node -> smallest kind index among non-prose link places
    out_sections = []
    resolved_prose = 0
    for s in sections:
        spans = []
        for link in s.links:
            dst = resolve(link.target)
            if link.kind == "prose":
                resolved_prose += dst >= 0
                if link.end <= link.start:
                    continue
                ok = dst >= 0 and dst != node and dst in edges
                if ok:
                    visible.add(dst)
                spans.append([int(link.start), int(link.end), int(dst) if ok else -1])
            elif link.kind in OTHER_KINDS and dst >= 0 and dst in edges:
                k = OTHER_KINDS.index(link.kind)
                found[dst] = min(found.get(dst, k), k)
        spans.sort(key=lambda x: (x[0], x[1]))
        out_sections.append([int(s.level), s.title, s.text, [int(b) for b in s.breaks], spans])
    other = [v for v in sorted(edges) if v not in visible and v != node]
    rank = {k: i for i, k in enumerate((1, 2, 3, 4, 0))}
    other.sort(key=lambda v: (rank[found.get(v, 0)], v))
    return {"s": out_sections, "x": [[v, found.get(v, 0)] for v in other]}, resolved_prose


def write_shards(records: dict[int, bytes], n_nodes: int, out: Path) -> dict:
    """records: node -> JSON bytes of the page record. One file per PAGES_PER_SHARD consecutive nodes."""
    missing = [n for n in range(n_nodes) if n not in records]
    if missing:
        raise ValueError(f"{len(missing)} pages missing, first {missing[:5]}")
    raw_total = gz_total = 0
    n_shards = (n_nodes + PAGES_PER_SHARD - 1) // PAGES_PER_SHARD
    for k in range(n_shards):
        nodes = range(k * PAGES_PER_SHARD, min((k + 1) * PAGES_PER_SHARD, n_nodes))
        raw = b'{"first":' + str(nodes[0]).encode() + b',"pages":[' + b",".join(records[n] for n in nodes) + b"]}"
        packed = gz(raw)
        write_atomic(out / "content" / f"p{k:04d}.json.gz", packed)
        raw_total += len(raw)
        gz_total += len(packed)
    return {"shards": n_shards, "pages_per_shard": PAGES_PER_SHARD, "raw_bytes": raw_total, "gzip_bytes": gz_total}


def index_prose_counts(index_dir: Path, n_nodes: int) -> np.ndarray:
    """Resolved prose links per page in the session-10 index (the cross-check for the re-parse)."""
    counts = np.zeros(n_nodes, np.int64)
    for f in sorted((index_dir / "articles").glob("article_*.npz")):
        with np.load(f) as z:
            src, kind = z["link_src"], z["link_kind"]
            counts += np.bincount(src[kind == 0], minlength=n_nodes)
    return counts


def export_content(out: Path, root: Path) -> dict:
    from data.articles import iter_pages
    from data.trwiki import article_dump_path
    from data.trwiki_graph import SUBGRAPH_PATH, Subgraph
    from nav_sets import nav_root
    from nav_text_index import MAIN_NS, Resolver, parse_article
    from wikirace.export.io import source

    started = time.perf_counter()
    sub = Subgraph.load(SUBGRAPH_PATH)
    graph = sub.graph
    resolve = Resolver.from_dump(sub.page_ids)
    node_of = {int(p): i for i, p in enumerate(sub.page_ids.tolist())}
    records: dict[int, bytes] = {}
    prose = np.zeros(graph.n_nodes, np.int64)
    dump = article_dump_path()
    for page in iter_pages(dump):
        if page.namespace != MAIN_NS or page.redirect is not None or page.id not in node_of:
            continue
        node = node_of[page.id]
        if node in records:
            raise ValueError(f"page {page.id} seen twice")
        rec, prose[node] = page_record(node, parse_article(page.text), resolve, graph.neighbors(node))
        records[node] = json_bytes(rec)
        if len(records) % 5000 == 0:
            print(f"{len(records)} pages parsed, {time.perf_counter() - started:.0f} s", flush=True)
    index_dir = nav_root() / "v2_local" / "10"
    expected = index_prose_counts(index_dir, graph.n_nodes)
    differ = np.flatnonzero(expected != prose)
    if differ.size:
        raise SystemExit(f"prose links differ from the text index on {differ.size} pages, first {differ[:5].tolist()}")
    sizes = write_shards(records, graph.n_nodes, out)
    record = {**sizes, "pages": len(records), "resolved_prose_links": int(prose.sum()),
              "index_check": "resolved prose links per page equal the session-10 index",
              "licence": "Türkçe Vikipedi, 1 Ekim 2026 dökümü · CC BY-SA 4.0",
              "sources": {"dump": source(dump, root), "subgraph": source(SUBGRAPH_PATH, root),
                          "index_manifest": source(index_dir / "manifest.json", root)},
              "seconds": round(time.perf_counter() - started, 1)}
    write_meta(out, "content", {k: v for k, v in record.items() if k != "seconds"})
    return record
