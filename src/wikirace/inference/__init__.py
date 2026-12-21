"""Application entry point for local, deterministic games."""

import json
from dataclasses import dataclass
from importlib.resources import files

from nav_env import play_core
from wikirace.agents import Policy, load_policy
from wikirace.data import load_engine, verify_file
from wikirace.navigation import Engine


@dataclass(frozen=True)
class Result:
    path: tuple[str, ...]
    node_ids: tuple[int, ...]
    clicks: int
    success: bool
    reason: str
    policy_steps: int


@dataclass(frozen=True)
class Navigator:
    engine: Engine
    policy: Policy

    @classmethod
    def load(cls, agent: str = "ppo_v1", *, seed: int = 0) -> "Navigator":
        from data.trwiki_graph import TRWIKI_INTERIM

        manifest = json.loads(files(__package__).joinpath("models.json").read_text(encoding="utf-8"))

        def verify(name):
            return verify_file(TRWIKI_INTERIM, manifest[name])

        policy = load_policy(agent.lower(), seed, verify)
        return cls(load_engine(verify), policy)

    def play(self, start: str, target: str) -> Result:
        articles = self.engine.articles
        game = play_core(self.engine.new_game(), self.policy, articles.resolve(start), articles.resolve(target))
        path = tuple(articles.titles[node] for node in game.path)
        return Result(path, tuple(game.path), game.clicks, game.reached, game.reason, game.policy_steps)
