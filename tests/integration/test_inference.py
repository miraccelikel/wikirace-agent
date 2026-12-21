import json
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

from nav_ppo_confirm import N4_MODEL, PPO_MODELS
from wikirace.core import Articles
from wikirace.data import verify_file
from wikirace.inference import Navigator
from wikirace.navigation import Engine


class Scores:
    def __init__(self, direction):
        self.direction = direction

    def title_scores(self, links, *args):
        return links * self.direction


def test_game_isolation_and_policy(maze):
    engine = Engine(Articles("ABCDEF"), maze, Scores(-1), Scores(1), Scores(-1))
    navigator = Navigator(engine, lambda point: 1)
    result = navigator.play("A", "F")
    assert result.success and result.path == ("A", "C", "E", "F")
    assert result.node_ids == (0, 2, 4, 5)
    assert result.clicks == 3 and result.policy_steps == 1
    assert navigator.play("E", "F").policy_steps == 0
    assert navigator.play("A", "F") == result
    loss = Navigator(engine, lambda point: 0).play("A", "F")
    assert not loss.success and loss.reason == "dead_end" and loss.clicks == 2
    with pytest.raises(ValueError, match="differ"):
        navigator.play("A", "A")


def test_model_identity(tmp_path):
    manifest = json.loads(files("wikirace.inference").joinpath("models.json").read_text(encoding="utf-8"))
    assert manifest["n4"]["sha256"] == N4_MODEL[2]
    for seed, (suffix, digest) in PPO_MODELS.items():
        entry = manifest[f"ppo_v1_{seed}"]
        assert entry["path"].endswith(suffix) and entry["sha256"] == digest
    for entry in manifest.values():
        assert not Path(entry["path"]).is_absolute() and ".." not in Path(entry["path"]).parts
    (tmp_path / "wrong").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_file(tmp_path, dict(manifest["b"], path="wrong"))


def test_legacy_module_inventory():
    root = Path(__file__).resolve().parents[2]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    expected = {p.stem for p in (root / "src").glob("*.py") if p.stem != "__init__"}
    assert set(config["tool"]["setuptools"]["py-modules"]) == expected
