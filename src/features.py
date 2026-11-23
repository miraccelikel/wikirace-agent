"""Features of the distance models (Phase 4, item 2).

For a (current page u, candidate v, target t, step k) quadruple, separately for each
text representation (TF-IDF, multilingual, BERTurk):

- candidate–target similarity: cosine of the candidate's title with the target's intro (free);
  in the intro model also the cosine of the candidate's intro with the target's intro (after a peek)
- page–target similarity: cosine of the current page's intro with the target's intro

and independently of the representation:

- candidate degree: the candidate's number of out-links, log(1 + degree)
- step count k

The title model uses only the free information; the intro model adds the intro
similarities revealed by peeking. Both models predict the same quantity (the shortest
path left to the target after clicking the candidate), so their predictions can be
compared directly.
"""
import numpy as np

from graph import Graph
from information import Information

LEVELS = ("title", "intro")


class FeatureBuilder:
    def __init__(self, graph: Graph, texts: dict[str, Information]):
        self.texts = texts
        self.log_degree = np.log1p(graph.out_degree()).astype(np.float32)

    def names(self, level: str) -> list[str]:
        names = [f"{text}_title_sim" for text in self.texts] + [f"{text}_page_sim" for text in self.texts]
        if level == "intro":
            names += [f"{text}_intro_sim" for text in self.texts]
        return names + ["log_degree", "step"]

    def build(self, current: int, candidates: np.ndarray, target: int, step: int, level: str) -> np.ndarray:
        """Feature matrix for the candidates (number of candidates x number of features)."""
        if level not in LEVELS:
            raise ValueError(f"Bilinmeyen seviye: {level}")
        n = len(candidates)
        page = np.array([current])
        columns = [info.title_scores(candidates, target) for info in self.texts.values()]
        columns += [np.full(n, info.intro_scores(page, target)[0]) for info in self.texts.values()]
        if level == "intro":
            columns += [info.intro_scores(candidates, target) for info in self.texts.values()]
        columns += [self.log_degree[candidates], np.full(n, step)]
        return np.column_stack(columns).astype(np.float32)
