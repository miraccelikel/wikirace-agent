"""App export on a small synthetic graph: formats, distance separation, labels, record checks, determinism."""
import gzip
import json

import numpy as np
import pytest

from graph import Graph
from nav_env import NavCore, fixed_policy
from nav_text_index import Link, Section
from wikirace.export import agents as ag
from wikirace.export import content, records
from wikirace.export.graph import csr_bytes, parse_csr
from wikirace.export.io import build_manifest, gz, json_bytes, read_json_gz
from wikirace.export.replay import stack
from wikirace.export.tasks import export_shortest, export_tasks, group
from wikirace.trace import play_trace
from wikirace.trace import record_game as play_recorded


def chain() -> Graph:
    """0 -> 1, 2, 3, 4; 1 -> 5; 2 -> 5; 3 -> 6; 5 -> 6; 4 -> 0. Target 6 is two clicks from 0."""
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 5), (3, 6), (5, 6), (4, 0)]
    return Graph.from_edges(7, [s for s, _ in edges], [t for _, t in edges])


class Scores:
    """title_scores stand-in: a fixed score per node."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def title_scores(self, nodes, target, current, step):
        return self.values[np.asarray(nodes)]


class Engine:
    def __init__(self, graph, ranking, bilge, phase4):
        self.graph = graph
        self.args = (graph, ranking, bilge, phase4)

    def new_game(self):
        return NavCore(*self.args)


def engine() -> Engine:
    # ranking prefers 4 (away from the target), Bilge prefers 3 (next to the target)
    return Engine(chain(), Scores([0, 1, 2, 3, 5, 0, 0]), Scores([0, .1, .2, .9, .3, .5, 0]),
                  Scores([-2.0] * 7))


def test_csr_round_trip_and_limits():
    g = chain()
    indptr, indices = parse_csr(csr_bytes(g.indptr, g.indices))
    assert np.array_equal(indptr, g.indptr) and np.array_equal(indices, g.indices)
    with pytest.raises(ValueError):
        csr_bytes(np.arange(1 << 16 + 1), np.arange(1 << 16))
    with pytest.raises(ValueError):
        parse_csr(b"XXXX" + bytes(8))


def test_gzip_is_deterministic():
    data = json_bytes({"b": 1, "a": "ç"})
    assert data == '{"a":"ç","b":1}'.encode()
    assert gz(data) == gz(data) and gzip.decompress(gz(data)) == data


def test_play_list_has_groups_only(tmp_path):
    assert [group(d) for d in (2, 3, 4, 5, 8)] == ["2", "3", "4", "5+", "5+"]
    with pytest.raises(ValueError):
        group(1)
    export_tasks(np.array([0, 4]), np.array([6, 6]), np.array([2, 7]), tmp_path, {})
    play = read_json_gz(tmp_path / "tasks" / "play.json.gz")
    assert play == {"set": "selection", "tasks": [[0, 6, "2"], [4, 6, "5+"]]}
    assert read_json_gz(tmp_path / "watch" / "tasks.json.gz")["d0"] == [2, 7]


def test_shortest_routes_have_the_recorded_length(tmp_path):
    export_shortest(chain(), np.array([0, 4]), np.array([6, 6]), np.array([2, 3]), tmp_path, {})
    assert read_json_gz(tmp_path / "watch" / "shortest.json.gz")["paths"] == [[0, 3, 6], [4, 0, 3, 6]]
    with pytest.raises(ValueError):
        export_shortest(chain(), np.array([0]), np.array([6]), np.array([3]), tmp_path, {})


def test_page_record_links():
    resolve = {"B": 1, "C": 2, "Self": 0, "Other": -2, "Red": -1, "T": 3, "Tab": 4}.get
    prose = [Link("B", "prose", 0, 1), Link("Other", "prose", 2, 3), Link("Self", "prose", 4, 5),
             Link("C", "prose", 6, 6), Link("Red", "prose", 7, 8)]
    sections = [Section(0, "", "B O S C R", [], prose),
                Section(2, "Ek", "x", [0], [Link("T", "template"), Link("Tab", "table"), Link("C", "table")])]
    rec, resolved = content.page_record(0, sections, resolve, np.array([1, 2, 3, 4, 5]))
    assert resolved == 3  # B, Self and the empty-label C resolve to game articles
    assert rec["s"][0][4] == [[0, 1, 1], [2, 3, -1], [4, 5, -1], [7, 8, -1]]
    # 2, 3, 4 and 5 are graph links not visible in the text: template, table, table, unknown
    assert rec["x"] == [[3, 1], [2, 2], [4, 2], [5, 0]]
    assert rec["s"][1][:4] == [2, "Ek", "x", [0]]


def test_shards_need_every_page(tmp_path):
    recs = {n: json_bytes({"s": [], "x": []}) for n in range(content.PAGES_PER_SHARD + 1)}
    sizes = content.write_shards(recs, len(recs), tmp_path)
    assert sizes["shards"] == 2
    second = read_json_gz(tmp_path / "content" / "p0001.json.gz")
    assert second["first"] == content.PAGES_PER_SHARD and len(second["pages"]) == 1
    del recs[3]
    with pytest.raises(ValueError, match="missing"):
        content.write_shards(recs, len(recs) + 1, tmp_path)


def test_hook_records_every_point_without_changing_the_game():
    e = engine()
    plain = play_recorded(e, fixed_policy("a0"), 0, 6)
    core = e.new_game()
    from nav_env import play_core

    play_core(core, fixed_policy("a0"), 0, 6)
    assert plain["path"].tolist() == core.path == [0, 4]  # the ranker leads into a dead end
    assert plain["game"] == [0, 2, 1, 1, 1, 1]
    switch = play_recorded(e, fixed_policy("a1"), 0, 6)
    assert switch["path"].tolist() == [0, 3, 6]  # Bilge's proposal, then the target link is clicked automatically
    ints = switch["ints"]
    assert ints[0].tolist() == [0, 0, 4, 4, 1, 1]  # clicks, page, links, candidates, a1 index, action
    assert switch["game"] == [1, 0, 2, 1, 1, 1]  # the automatic target click is not a forward choice
    s = stack([(1, switch), (0, plain)])
    assert s["games"][:, 0].tolist() == [0, 1] and s["point_task"].tolist() == sorted(s["point_task"].tolist())


def test_closer_counts_and_watch_files(tmp_path):
    g = chain()
    e = engine()
    r = stack([(0, play_recorded(e, fixed_policy("a1"), 0, 6)), (1, play_recorded(e, fixed_policy("a0"), 1, 6))])
    dist = g.distances_to(6)
    cols = ag.from_replay(r, g, np.array([6, 6]), lambda t: dist)
    assert cols["d"][0] == 2 and cols["nc"][0] == 1  # only 3 is one click closer from 0
    assert cols["dk"][0].tolist() == [3, 1, 2, 2] + [-2] * 6  # candidates 4, 3, 2, 1 in ranking order
    ag.export_runs({"n4": cols}, 2, tmp_path, {"replayed": ["n4"]})
    watch = read_json_gz(tmp_path / "watch" / "n4" / "t000.json.gz")
    point = watch["tasks"][0]["pts"][0]
    assert point["k"] == r["top"][0, :4].tolist() and point["a"] == 1 and point["d"] == 2
    routes = (tmp_path / "routes" / "r000.json.gz").read_bytes()
    assert b'"d"' not in gzip.decompress(routes)
    assert read_json_gz(tmp_path / "routes" / "r000.json.gz")["tasks"][0]["n4"] == [[0, 3, 6], True, "reached", 2]
    first = {p.name: p.read_bytes() for p in tmp_path.rglob("*.gz")}
    ag.export_runs({"n4": cols}, 2, tmp_path, {"replayed": ["n4"]})
    assert first == {p.name: p.read_bytes() for p in tmp_path.rglob("*.gz")}


def test_chunk_records_and_replay_check(tmp_path):
    from nav_training_states import Recorder

    g = chain()
    e = engine()
    rec = Recorder(g, np.zeros(8, np.int64), np.zeros(0, np.int32))
    core = e.new_game()
    core.on_choice = rec
    rec.core = core
    games = []
    for t, (s, policy) in enumerate(((0, fixed_policy("a1")), (1, fixed_policy("a0")))):
        rec.start_game(0, t, 6)
        point = core.reset(s, 6)
        steps = []
        while point is not None:
            a = policy(point)
            rec.set_action(point, a)
            steps.append(a)
            point = core.step(a)
        rec.end_game(core.path)
        games.append([0, t, int(core.reached), 0, core.clicks, core.forward_choices, core.policy_steps, len(steps),
                      steps.count(1), 0, steps[0] if steps else -1])
    arrays = rec.arrays(games)
    arrays["p"] = np.full(int(arrays["games"][:, 6].sum()), 0.9)
    np.savez(tmp_path / "X_chunk00.npz", **arrays)
    from wikirace.export.io import sha256_file

    (tmp_path / "manifest.json").write_text(json.dumps(
        {"chunks": {"X_chunk00": {"sha256": sha256_file(tmp_path / "X_chunk00.npz")}}}))
    c = records.load_chunks([tmp_path / "X_chunk00.npz"], tmp_path / "manifest.json", 2)
    sel = {"starts": np.array([0, 1]), "targets": np.array([6, 6])}
    r = stack([(0, play_recorded(e, fixed_policy("a1"), 0, 6)), (1, play_recorded(e, fixed_policy("a0"), 1, 6))])
    assert records.check_chunk_agent(r, c, sel)["mismatches"] == 0
    wrong = stack([(0, play_recorded(e, fixed_policy("a0"), 0, 6)), (1, play_recorded(e, fixed_policy("a0"), 1, 6))])
    assert records.check_chunk_agent(wrong, c, sel)["mismatches"] > 0
    cols = ag.from_chunks(c)
    assert cols["p"][0] == 0.9 and cols["nc"][0] == 1
    (tmp_path / "X_chunk00.npz").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="hash"):
        records.load_chunks([tmp_path / "X_chunk00.npz"], tmp_path / "manifest.json", 2)


def test_manifest_lists_hashes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"x")
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "graph.json").write_bytes(json_bytes({"n": 1}))
    m = build_manifest(tmp_path)
    assert set(m["files"]) == {"a/x.bin", "meta/graph.json"} and m["stages"] == {"graph": {"n": 1}}
    before = (tmp_path / "manifest.json").read_bytes()
    build_manifest(tmp_path)
    assert (tmp_path / "manifest.json").read_bytes() == before


def test_live_trace_equals_exported_trace(tmp_path):
    """play_trace (the call a live service would make) gives the exported watch entry."""
    e = engine()
    r = stack([(0, play_recorded(e, fixed_policy("a1"), 0, 6))])
    g = e.graph
    ag.export_runs({"n4": ag.from_replay(r, g, np.array([6]), lambda t: g.distances_to(t))}, 1, tmp_path, {})
    exported = read_json_gz(tmp_path / "watch" / "n4" / "t000.json.gz")["tasks"][0]
    assert play_trace(e, fixed_policy("a1"), 0, 6, labels=True) == exported
    plain = play_trace(e, fixed_policy("a1"), 0, 6)
    assert "d" not in plain["pts"][0] and plain["path"] == exported["path"]
