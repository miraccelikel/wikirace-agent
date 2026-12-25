"""Command line of the app export; see the package docstring."""
import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from wikirace.export import agents as ag
from wikirace.export import records
from wikirace.export.io import build_manifest, json_bytes, sha256_file, source, write_atomic, write_meta
from wikirace.export.replay import RUNS, cache_dir, replay


def _root() -> Path:
    from paths import PROJECT_ROOT

    return PROJECT_ROOT


def _selection() -> dict:
    import nav_sets

    sel = nav_sets.load_development_set("selection")
    return {"starts": np.asarray(sel.starts), "targets": np.asarray(sel.targets), "d0": np.asarray(sel.distances)}


def _graph():
    import datasets

    return datasets.load_graph("trwiki")


def _dist_of(graph):
    @lru_cache(maxsize=None)
    def dist(target: int) -> np.ndarray:
        return graph.distances_to(target)
    return dist


def cmd_graph(out: Path) -> None:
    from data.trwiki_graph import SUBGRAPH_PATH
    from wikirace.export.graph import export_graph

    graph, titles = _graph()
    print(export_graph(graph, titles, out, {"subgraph": source(SUBGRAPH_PATH, _root())}))


def cmd_tasks(out: Path) -> None:
    from nav_sets import ACTIVE, nav_root
    from wikirace.export.tasks import export_tasks

    sel = _selection()
    version, file = ACTIVE["selection"]
    print(export_tasks(sel["starts"], sel["targets"], sel["d0"], out,
                       {"selection": source(nav_root() / version / file, _root())}))


def cmd_shortest(out: Path) -> None:
    from data.trwiki_graph import SUBGRAPH_PATH
    from nav_sets import ACTIVE, nav_root
    from wikirace.export.tasks import export_shortest

    sel = _selection()
    graph, _ = _graph()
    version, file = ACTIVE["selection"]
    print(export_shortest(graph, sel["starts"], sel["targets"], sel["d0"], out,
                          {"selection": source(nav_root() / version / file, _root()),
                           "subgraph": source(SUBGRAPH_PATH, _root())}))


def cmd_content(out: Path) -> None:
    from wikirace.export.content import export_content

    print(export_content(out, _root()))


def cmd_infobox(out: Path) -> None:
    from wikirace.export.infobox import export_infobox

    print(export_infobox(out, _root()))


def _validation_path() -> Path:
    return cache_dir() / "validation.json"


def cmd_validate(out: Path) -> None:
    from nav_sets import nav_root

    started = time.perf_counter()
    nav = nav_root()
    sel = _selection()
    graph, _ = _graph()
    dist = _dist_of(graph)
    n = len(sel["starts"])
    result = {"set": "selection", "tasks": n, "runs": {}}
    base_a = nav / "pre_rl_v1" / "selection"
    base_d = nav / "ppo_pilot_v1" / "selection"
    audit = nav / "route_audit_v1" / "replay.npz"
    b_files = sorted((nav / "v2_local" / "20A" / "chunks").glob("B_chunk*.npz"))
    root = _root()
    for run in RUNS:
        path = cache_dir() / f"{run}.npz"
        r = records.load_npz(path)
        if run == "n4":
            check = records.check_ranker(r, sel, dist, base_a)
            srcs = [base_a / "a0_games.npz", base_a / "a0_decisions.npz"]
        elif run == "b":
            rec = records.load_chunks(b_files, nav / "v2_local" / "20A" / "manifest.json", n)
            check = records.check_chunk_agent(r, rec, sel)
            srcs = [nav / "v2_local" / "20A" / "manifest.json"]
        else:
            seed = RUNS[run][1]
            check = records.check_ppo(r, seed, sel, dist, base_d, audit)
            srcs = [base_d / f"seed{seed}_full.npz", audit]
        won = int(r["games"][:, 1].sum())
        result["runs"][run] = {"replay": source(path, root), "records": [source(p, root) for p in srcs],
                               "games": n, "won": won, **check}
        print(f"{run}: {check['checks']} checks, {check['mismatches']} mismatches, won {won}/{n}", flush=True)
    result["mismatches"] = sum(v["mismatches"] for v in result["runs"].values())
    write_atomic(_validation_path(), json_bytes(result))  # no timings: the file is hashed into the agent meta
    write_meta(out, "validation", result)
    if result["mismatches"]:
        raise SystemExit(f"{result['mismatches']} mismatches: see {_validation_path()}")
    print(f"validation passed in {time.perf_counter() - started:.1f} s")


def cmd_agents(out: Path) -> None:
    from nav_sets import nav_root

    val = json.loads(_validation_path().read_text(encoding="utf-8"))
    if val["mismatches"] != 0:
        raise SystemExit("replays did not pass validation")
    nav = nav_root()
    sel = _selection()
    n = len(sel["starts"])
    graph, _ = _graph()
    dist = _dist_of(graph)
    root = _root()
    runs, chunk_sources = {}, {}
    b_rec = records.load_chunks(sorted((nav / "v2_local" / "20A" / "chunks").glob("B_chunk*.npz")),
                                nav / "v2_local" / "20A" / "manifest.json", n)
    for run in RUNS:
        path = cache_dir() / f"{run}.npz"
        if sha256_file(path) != val["runs"][run]["replay"]["sha256"]:
            raise SystemExit(f"{run}: replay changed after validation")
        r = records.load_npz(path)
        runs[run] = ag.from_replay(r, graph, sel["targets"], dist, b_rec["p_all"] if run == "b" else None)
        print(f"{run}: labels done", flush=True)
    b = runs["b"]
    if not (np.array_equal(b["d"], b_rec["label_d_current"]) and np.array_equal(b["nc"], b_rec["label_n_optimal"])
            and np.array_equal(b["dk"], b_rec["label_d_top"])):
        raise SystemExit("distance labels of the supervised selector differ from its record")
    for run, (session, prefix) in ag.CHUNK_RUNS.items():
        folder = nav / "v2_local" / session
        files = sorted((folder / "chunks").glob(f"{prefix}_chunk*.npz"))
        runs[run] = ag.from_chunks(records.load_chunks(files, folder / "manifest.json", n))
        chunk_sources[run] = {"manifest": source(folder / "manifest.json", root), "chunks": len(files)}
    order = ["n4", "b", "ppo0", "ppo1", "ppo2", "bp", "c0", "c1", "c2", "g"]
    sources = {"replayed": list(RUNS), "validation": source(_validation_path(), root), "records": chunk_sources}
    print(json.dumps(ag.export_runs({k: runs[k] for k in order}, n, out, sources)["runs"], indent=1))


def cmd_results(out: Path) -> None:
    from nav_sets import nav_root
    from wikirace.export.results import export_results

    print(export_results(nav_root(), _root(), out))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m wikirace.export")
    parser.add_argument("command", choices=("graph", "tasks", "shortest", "content", "infobox", "replay", "validate",
                                            "agents", "results", "manifest"))
    parser.add_argument("run", nargs="?", choices=tuple(RUNS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or _root() / "app" / "public" / "data"
    if args.command == "replay":
        if args.run is None:
            parser.error("replay needs a run")
        replay(args.run, args.workers)
    elif args.command == "manifest":
        m = build_manifest(out)
        print(f"{len(m['files'])} files, {m['total_bytes'] / 1e6:.1f} MB")
    else:
        {"graph": cmd_graph, "tasks": cmd_tasks, "shortest": cmd_shortest, "content": cmd_content,
         "infobox": cmd_infobox, "validate": cmd_validate, "agents": cmd_agents,
         "results": cmd_results}[args.command](out)


if __name__ == "__main__":
    main()
