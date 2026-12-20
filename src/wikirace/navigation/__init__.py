"""Shared scoring resources and isolated G1 game state."""

from dataclasses import dataclass

from graph import Graph
from nav_env import NavCore
from wikirace.core import Articles


@dataclass(frozen=True)
class Engine:
    articles: Articles
    graph: Graph
    ranking: object
    bilge: object
    phase4: object

    def __post_init__(self):
        if len(self.articles.titles) != self.graph.n_nodes:
            raise ValueError("Article count does not match the graph")

    def new_game(self) -> NavCore:
        return NavCore(self.graph, self.ranking, self.bilge, self.phase4)
