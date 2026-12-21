"""Graph export: forward and reverse adjacency (CSR) and display titles.

Binary layout (little endian): b"WRG1", uint32 n_nodes, uint32 n_edges, uint32 indptr[n_nodes + 1],
uint16 indices[n_edges]. Node ids fit in uint16 (the game graph has 29,178 nodes); offsets stay 4-byte aligned so the
browser can view the buffer as typed arrays without copying. Rows keep the graph's sorted neighbour order.
"""
import struct
from pathlib import Path

import numpy as np

from wikirace.export.io import gz, write_atomic, write_json_gz, write_meta

MAGIC = b"WRG1"


def csr_bytes(indptr: np.ndarray, indices: np.ndarray) -> bytes:
    n = len(indptr) - 1
    if n >= 1 << 16:
        raise ValueError("node ids must fit in uint16")
    if indptr[0] != 0 or indptr[-1] != len(indices) or np.any(np.diff(indptr) < 0):
        raise ValueError("invalid CSR offsets")
    head = MAGIC + struct.pack("<II", n, len(indices))
    return head + np.asarray(indptr, "<u4").tobytes() + np.asarray(indices, "<u2").tobytes()


def parse_csr(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    if data[:4] != MAGIC:
        raise ValueError("not a WRG1 graph file")
    n, m = struct.unpack_from("<II", data, 4)
    indptr = np.frombuffer(data, "<u4", n + 1, 12).astype(np.int64)
    indices = np.frombuffer(data, "<u2", m, 12 + 4 * (n + 1)).astype(np.int64)
    return indptr, indices


def display_title(title: str) -> str:
    return title.replace("_", " ")


def export_graph(graph, titles: list[str], out: Path, sources: dict) -> dict:
    if len(titles) != graph.n_nodes:
        raise ValueError("title count does not match the graph")
    rev = graph.reversed
    sizes = {}
    for name, g in (("forward", graph), ("reverse", rev)):
        raw = csr_bytes(np.asarray(g.indptr), np.asarray(g.indices))
        packed = gz(raw)
        write_atomic(out / "graph" / f"{name}.bin.gz", packed)
        sizes[name] = {"raw": len(raw), "gzip": len(packed)}
    raw = write_json_gz(out / "graph" / "titles.json.gz", [display_title(t) for t in titles])
    sizes["titles"] = {"raw": raw, "gzip": (out / "graph" / "titles.json.gz").stat().st_size}
    record = {"n_nodes": int(graph.n_nodes), "n_edges": int(len(graph.indices)), "sizes": sizes, "sources": sources}
    write_meta(out, "graph", record)
    return record
