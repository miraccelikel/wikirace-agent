"""Sıfırdan TF-IDF ve kosinüs benzerliği (Manning, Raghavan, Schütze 2008, bölüm 6).

Terim ağırlığı (1 + log tf) * log(N / df) ile hesaplanır ve her vektör birim
uzunluğa getirilir; böylece iki metnin kosinüs benzerliği vektörlerinin iç
çarpımıdır. Sözlük ve IDF (TfidfModel) bir kez bir derlemden öğrenilir; aynı
model farklı metin türlerini (ör. başlıklar ve giriş metinleri) aynı uzaya
taşır, böylece bir başlık vektörü bir giriş vektörüyle karşılaştırılabilir.
Vektörler NumPy dizileriyle seyrek (CSR) tutulur.
"""
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

# Harf ve rakamlardan oluşan sözcükler (Unicode); alt çizgi ve noktalama ayırıcıdır
TOKEN_RE = re.compile(r"[^\W_]+")


CIRCUMFLEX = str.maketrans("âÂîÎûÛ", "aAiIuU")


def tokenize(text: str, turkish: bool = False) -> list[str]:
    """Metni küçük harfli sözcüklere ayırır.

    turkish=True iki Türkçe kuralı uygular: I/İ harflerinin küçüğü ı/i'dir
    (str.lower() tek başına "I" -> "i" yapar) ve şapkalı harfler düzleştirilir,
    çünkü metinlerde tutarsız kullanılırlar ("Melâmîlik" / "Melamilik").
    """
    if turkish:
        text = text.replace("I", "ı").replace("İ", "i").translate(CIRCUMFLEX)
    return TOKEN_RE.findall(text.lower())


class TfidfMatrix:
    """Satırları birim uzunluklu TF-IDF vektörleri olan seyrek matris."""

    def __init__(self, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, n_terms: int):
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.n_terms = n_terms
        self._postings: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._cache: tuple[int, int, np.ndarray] | None = None

    @property
    def n_rows(self) -> int:
        return len(self.indptr) - 1

    def row(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = self.indptr[i], self.indptr[i + 1]
        return self.indices[start:end], self.data[start:end]

    def _inverted_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Terim -> (satır, ağırlık) listeleri; ilk kullanımda bir kez kurulur."""
        if self._postings is None:
            rows = np.repeat(np.arange(self.n_rows, dtype=np.int32), np.diff(self.indptr))
            order = np.argsort(self.indices, kind="stable")
            pointers = np.zeros(self.n_terms + 1, dtype=np.int64)
            np.cumsum(np.bincount(self.indices, minlength=self.n_terms), out=pointers[1:])
            self._postings = (pointers, rows[order], self.data[order])
        return self._postings

    def similarities_to(self, query: "TfidfMatrix", row: int) -> np.ndarray:
        """Bu matrisin bütün satırlarının, query matrisinin row. satırıyla kosinüs benzerliği.

        Yalnızca sorgu vektörünün terimlerinin geçtiği satırlar taranır (ters
        indeks). Bir oyunun bütün adımları aynı hedefe sorulduğu için son sonuç saklanır.
        """
        if self._cache is None or self._cache[:2] != (id(query), row):
            pointers, posting_rows, posting_weights = self._inverted_index()
            terms, weights = query.row(row)
            starts = pointers[terms]
            lengths = pointers[terms + 1] - starts
            offsets = np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(int(lengths.sum()))
            products = posting_weights[offsets] * np.repeat(weights, lengths)
            values = np.bincount(posting_rows[offsets], weights=products, minlength=self.n_rows)
            self._cache = (id(query), row, values)
        return self._cache[2]

    def similarity(self, i: int, query: "TfidfMatrix", j: int) -> float:
        return float(self.similarities_to(query, j)[i])

    def save(self, path: Path) -> None:
        np.savez_compressed(path, indptr=self.indptr, indices=self.indices, data=self.data, n_terms=self.n_terms)

    @classmethod
    def load(cls, path: Path) -> "TfidfMatrix":
        with np.load(path) as f:
            return cls(f["indptr"], f["indices"], f["data"], int(f["n_terms"]))


class TfidfModel:
    """Bir derlemden öğrenilen sözlük ve IDF ağırlıkları."""

    def __init__(self, vocabulary: list[str], idf: np.ndarray, turkish: bool = False):
        self.vocabulary = vocabulary
        self.idf = idf
        self.turkish = turkish
        self._term_ids = {term: i for i, term in enumerate(vocabulary)}

    @classmethod
    def fit(cls, documents: Iterable[str], turkish: bool = False) -> "TfidfModel":
        return cls._fit_counts([Counter(tokenize(doc, turkish)) for doc in documents], turkish)

    @classmethod
    def fit_transform(cls, documents: Iterable[str], turkish: bool = False) -> tuple["TfidfModel", TfidfMatrix]:
        """Modeli öğrenip aynı belgeleri dönüştürür; metinler yalnızca bir kez sözcüklere ayrılır."""
        counts = [Counter(tokenize(doc, turkish)) for doc in documents]
        model = cls._fit_counts(counts, turkish)
        return model, model._vectorize(counts)

    @classmethod
    def _fit_counts(cls, counts: list[Counter], turkish: bool) -> "TfidfModel":
        document_frequency = Counter(term for c in counts for term in c)
        vocabulary = sorted(document_frequency)
        n_docs = len(counts)
        idf = np.array([math.log(n_docs / document_frequency[term]) for term in vocabulary])
        return cls(vocabulary, idf, turkish)

    def transform(self, documents: Iterable[str]) -> TfidfMatrix:
        """Metinleri bu modelin uzayında vektörlere çevirir; sözlükte olmayan terimler atlanır."""
        return self._vectorize([Counter(tokenize(doc, self.turkish)) for doc in documents])

    def _vectorize(self, counts: list[Counter]) -> TfidfMatrix:
        indptr = np.zeros(len(counts) + 1, dtype=np.int64)
        indices, data = [], []
        for i, c in enumerate(counts):
            known = [(self._term_ids[term], n) for term, n in c.items() if term in self._term_ids]
            ids = np.array([t for t, _ in known], dtype=np.int32)
            tf = np.array([n for _, n in known], dtype=np.float64)
            order = np.argsort(ids)
            ids, weights = ids[order], (1 + np.log(tf[order])) * self.idf[ids[order]]
            # Bütün belgelerde geçen terimlerin ağırlığı sıfırdır; saklamaya gerek yok
            ids, weights = ids[weights > 0], weights[weights > 0]
            norm = np.linalg.norm(weights)
            if norm > 0:
                weights /= norm
            indices.append(ids)
            data.append(weights)
            indptr[i + 1] = indptr[i] + len(ids)
        return TfidfMatrix(
            indptr,
            np.concatenate(indices) if indices else np.empty(0, dtype=np.int32),
            np.concatenate(data) if data else np.empty(0),
            len(self.vocabulary),
        )

    def save(self, path: Path) -> None:
        np.savez_compressed(path, vocabulary=np.array(self.vocabulary), idf=self.idf, turkish=self.turkish)

    @classmethod
    def load(cls, path: Path) -> "TfidfModel":
        with np.load(path) as f:
            return cls(f["vocabulary"].tolist(), f["idf"], bool(f["turkish"]))
