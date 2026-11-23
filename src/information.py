"""Information the agent can see about the candidates.

In the information-cost game a candidate's title-based score is free; its intro-based
score is revealed only by peeking at the candidate. The agent already knows the intros
of the current page and of the target. Scores are the cosine similarity of the
candidate's text with the target's intro; the text representation can be TF-IDF or an
off-the-shelf embedding model (RQ3). In Phase 4 they are replaced by the title and
intro distance models.
"""
from typing import Protocol

import numpy as np

from tfidf import TfidfMatrix


class Information(Protocol):
    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        """Title-based scores of the candidates (free)."""
        ...

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        """Intro-based scores of the candidates (after a peek)."""
        ...


class TfidfInformation:
    def __init__(self, titles: TfidfMatrix, intros: TfidfMatrix):
        self.titles = titles
        self.intros = intros

    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.titles.similarities_to(self.intros, target)[candidates]

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.intros.similarities_to(self.intros, target)[candidates]


class EmbeddingInformation:
    """Title and intro embeddings (rows have unit length); cosine = dot product."""

    def __init__(self, titles: np.ndarray, intros: np.ndarray):
        self.titles = titles
        self.intros = intros

    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.titles[candidates] @ self.intros[target]

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.intros[candidates] @ self.intros[target]
