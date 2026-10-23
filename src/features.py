"""Mesafe modellerinin özellikleri (4. aşama, 2. madde).

Bir (bulunulan sayfa u, aday v, hedef t, adım k) dörtlüsü için, her metin temsili
(TF-IDF, çok dilli, BERTurk) için ayrı ayrı:

- aday–hedef benzerliği: adayın başlığının hedefin girişine kosinüsü (bedava);
  giriş modelinde ayrıca adayın girişinin hedefin girişine kosinüsü (göz atınca)
- sayfa–hedef benzerliği: bulunulan sayfanın girişinin hedefin girişine kosinüsü

ve temsilden bağımsız olarak:

- aday derecesi: adayın çıkan link sayısı, log(1 + derece)
- adım sayısı k

Başlık modeli yalnızca bedava bilgiyi kullanır; giriş modeli bunlara göz atınca
açılan giriş benzerliklerini ekler. İki model de aynı şeyi tahmin eder (adaya
tıklanırsa hedefe kalan en kısa yol), böylece tahminleri doğrudan karşılaştırılabilir.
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
        """Adaylar için özellik matrisi (aday sayısı x özellik sayısı)."""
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
