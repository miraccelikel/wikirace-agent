"""Python reference for the browser BFS test: SHA-256 of distances_to(target) (int32 little endian) for a few
selection targets, plus d0 of their tasks. Run from the repository root:

    PYTHONPATH=src python app/tests/fixtures/make_bfs_fixture.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np

import datasets
import nav_sets

graph, _ = datasets.load_graph("trwiki")
sel = nav_sets.load_development_set("selection")
targets = np.asarray(sel.targets)
picked = sorted({int(targets[i]) for i in (0, 400, 1522, 2000, 3199)})
out = {"targets": {}}
for t in picked:
    d = graph.distances_to(t).astype("<i4")
    out["targets"][str(t)] = {"sha256": hashlib.sha256(d.tobytes()).hexdigest(), "reachable": int((d >= 0).sum()),
                              "max": int(d.max())}
path = Path(__file__).with_name("bfs_python.json")
path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(path, out)
