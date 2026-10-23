"""Ajanın adaylar hakkında görebildiği bilgi.

Bilgi maliyetli oyunda bir adayın başlık temelli puanı bedavadır; giriş
metni temelli puanı ancak adaya göz atınca açılır. Ajan bulunduğu sayfanın
ve hedefin giriş metnini zaten bilir. Puanlar, adayın ilgili metninin hedefin
giriş metniyle kosinüs benzerliğidir; metin temsili TF-IDF ya da hazır bir
gömme modeli olabilir (AS3). 4. aşamada yerlerini başlık ve giriş mesafe
modelleri alır.
"""
from typing import Protocol

import numpy as np

from tfidf import TfidfMatrix


class Information(Protocol):
    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        """Adayların başlık temelli puanı (bedava)."""
        ...

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        """Adayların giriş metni temelli puanı (göz atınca)."""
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
    """Başlık ve giriş gömmeleri (satırlar birim uzunlukta); kosinüs = iç çarpım."""

    def __init__(self, titles: np.ndarray, intros: np.ndarray):
        self.titles = titles
        self.intros = intros

    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.titles[candidates] @ self.intros[target]

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.intros[candidates] @ self.intros[target]
