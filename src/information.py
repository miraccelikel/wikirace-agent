"""Ajanın adaylar hakkında görebildiği bilgi.

Bilgi maliyetli oyunda bir adayın başlık temelli puanı bedavadır; giriş
metni temelli puanı ancak adaya göz atınca açılır. Ajan bulunduğu sayfanın
ve hedefin giriş metnini zaten bilir. 2. aşamada iki puan da adayın ilgili
metninin hedefin giriş metniyle TF-IDF kosinüs benzerliğidir; 4. aşamada
yerlerini başlık ve giriş mesafe modelleri alır.
"""
import numpy as np

from tfidf import TfidfMatrix


class TfidfInformation:
    def __init__(self, titles: TfidfMatrix, intros: TfidfMatrix):
        self.titles = titles
        self.intros = intros

    def title_scores(self, candidates: np.ndarray, target: int) -> np.ndarray:
        """Adayların başlıklarının hedefin girişine benzerliği (bedava)."""
        return self.titles.similarities_to(self.intros, target)[candidates]

    def intro_scores(self, candidates: np.ndarray, target: int) -> np.ndarray:
        """Adayların giriş metinlerinin hedefin girişine benzerliği (göz atınca)."""
        return self.intros.similarities_to(self.intros, target)[candidates]
