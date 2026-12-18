"""P1 (session 09) checks: information boundaries of N4 and PPO-Full v1, and denominators of the route audit."""
import bz2
import json
import zipfile

import numpy as np
import pytest

from features import FeatureBuilder
from graph import Graph
from nav_env import FEATURES
from nav_route_report import arrival, breakdown
from nav_sets import nav_root
from nav_v2_checks import checkpoint_steps, dump_probe, model_features

N4_TEXTS = ("tfidf", "multilingual", "berturk", "bilge")
N4_FEATURES = [f"{t}_title_sim" for t in N4_TEXTS] + [f"{t}_page_sim" for t in N4_TEXTS] + ["log_degree", "step"]
FORBIDDEN = ("distance", "d0", "bfs", "in_link", "inlink", "in_degree", "backlink", "target_links", "intro_link",
             "task", "remaining")


class _Constant:
    """Stand-in for a text representation: fixed similarities, no graph access."""

    def title_scores(self, candidates, target):
        return np.full(len(candidates), 0.5)

    def intro_scores(self, pages, target):
        return np.full(len(pages), 0.25)


def test_n4_title_features_have_no_direction_indicator():
    builder = FeatureBuilder(Graph.from_edges(2, [0], [1]), {t: _Constant() for t in N4_TEXTS})
    names = builder.names("title")
    assert names == N4_FEATURES
    assert not [n for n in names if any(f in n for f in FORBIDDEN)]


def test_degree_feature_is_out_degree_never_in_degree():
    # Node 3 has many in-links and no out-links; node 0 has three out-links and no in-links.
    graph = Graph.from_edges(5, [0, 0, 0, 1, 2, 4], [1, 2, 3, 3, 3, 3])
    builder = FeatureBuilder(graph, {"tfidf": _Constant()})
    x = builder.build(current=0, candidates=np.array([0, 3]), target=3, step=1, level="title")
    degree = x[:, builder.names("title").index("log_degree")]
    assert np.allclose(degree, np.log1p([3, 0]))


def test_frozen_n4_model_header_matches_the_free_features():
    model = nav_root() / "rankers_v1" / "C_lambdarank.txt"
    if not model.exists():
        pytest.skip("local N4 model not available")
    with model.open(encoding="utf-8") as f:
        header = next(line for line in f if line.startswith("feature_names="))
    assert header.strip().split("=", 1)[1].split() == N4_FEATURES


def test_ppo_observation_has_twelve_free_fields_only():
    assert len(FEATURES) == 12
    assert not [n for n in FEATURES if any(f in n for f in FORBIDDEN)]


def _records(rows):
    cols = ("seed", "game", "clicks", "remaining", "agree", "a0_ok", "a1_ok", "action", "on_path", "first_error")
    return {c: np.array([r[i] for r in rows], dtype=float) for i, c in enumerate(cols)}


def test_arrival_separates_start_distance_from_remaining_distance():
    # game 0 starts at d = 2 and errs at once; game 1 starts at d = 4, arrives at d = 2 on the path, then errs;
    # game 2 starts at d = 3 and has already left the optimal route before reaching d = 2.
    r = _records([(0, 0, 0, 2, 0, 0, 0, 0, 1, 1),
                  (0, 1, 0, 4, 1, 1, 1, 0, 1, 0), (0, 1, 1, 3, 1, 1, 1, 0, 1, 0), (0, 1, 2, 2, 0, 1, 0, 1, 1, 3),
                  (0, 2, 0, 3, 0, 0, 0, 0, 1, 2), (0, 2, 1, 2, 0, 1, 0, 0, 0, 0)])
    out = arrival(r, np.array([2, 4, 3]))
    assert out["2"] == {"exposed": 1, "errors": 1, "by_type": [1, 0, 0], "rate": 1.0}
    assert out["4"] == {"exposed": 1, "errors": 1, "by_type": [0, 0, 1], "rate": 1.0}
    assert out["3"]["exposed"] == 0 and out["5"]["exposed"] == 0


def test_breakdown_pools_far_distances_and_counts_first_and_later_clicks_apart():
    r = _records([(0, 0, 0, 6, 0, 1, 0, 0, 1, 0), (0, 0, 1, 5, 0, 0, 1, 1, 1, 0), (0, 0, 2, 4, 0, 1, 0, 1, 1, 3),
                  (0, 1, 0, 5, 1, 1, 1, 0, 1, 0)])
    out = breakdown(r)
    assert out["all"]["5"]["risk"]["exposed"] == 3  # remaining 6 and 5 share the 5+ row; agreement included
    assert out["first"]["5"]["conditional"]["decisions"] == 1
    assert out["later"]["5"]["conditional"]["decisions"] == 1
    assert out["later"]["4"]["risk"] == {"exposed": 1, "errors": 1, "by_type": [0, 0, 1], "rate": 1.0}
    assert out["all"]["0"]["conditional"]["ppo"] == 2 / 3


def test_checkpoint_steps_and_model_features_read_files_without_loading_models(tmp_path):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("data", json.dumps({"num_timesteps": 300000, "gamma": 1.0}))
    assert checkpoint_steps(archive) == 300000
    text = tmp_path / "model.txt"
    text.write_text("tree\nversion=v4\nfeature_names=a b step\nfeature_infos=x\n", encoding="utf-8")
    assert model_features(text) == ["a", "b", "step"]


def test_dump_probe_stops_at_the_byte_limit_and_counts_main_articles(tmp_path):
    page = "<page><title>{t}</title><ns>{ns}</ns><id>{i}</id>{r}<revision><text>{x}</text></revision></page>"
    body = "".join(page.format(t=f"P{i}", ns=0 if i % 3 else 4, i=i, r="<redirect title='Q'/>" if i == 5 else "",
                               x="lorem " * 50) for i in range(1, 400))
    path = tmp_path / "dump.xml.bz2"
    path.write_bytes(bz2.compress(f"<mediawiki xmlns='x'>{body}</mediawiki>".encode()))
    full = dump_probe(path, 10**9, {1, 2, 3, 5})
    assert full["pages"] == 399 and full["main_articles"] == 399 - 133 - 1
    assert full["wanted_pages"] == 2 and full["compressed_bytes_read"] == path.stat().st_size
    part = dump_probe(path, 200, {1})
    assert part["compressed_bytes_read"] == 200 and part["pages"] < 399
