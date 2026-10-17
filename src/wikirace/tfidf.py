"""Sıfırdan TF-IDF ve kosinüs benzerliği (Manning, Raghavan, Schütze 2008, bölüm 6).

Terim ağırlığı (1 + log tf) * log(N / df) ile hesaplanır ve her belge vektörü
birim uzunluğa getirilir; böylece iki belgenin kosinüs benzerliği vektörlerinin
iç çarpımıdır. Belge-terim matrisi NumPy dizileriyle seyrek (CSR) tutulur.
"""
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

# Harf ve rakamlardan oluşan sözcükler (Unicode); alt çizgi ve noktalama ayırıcıdır
TOKEN_RE = re.compile(r"[^\W_]+")


def tokenize(text: str, turkish: bool = False) -> list[str]:
    """Metni küçük harfli sözcüklere ayırır.

    Türkçede I/İ harflerinin küçüğü ı/i olduğu için str.lower() tek başına
    yanlış sonuç verir ("I" -> "i"); turkish=True bu iki harfi önce dönüştürür.
    """
    if turkish:
        text = text.replace("I", "ı").replace("İ", "i")
    return TOKEN_RE.findall(text.lower())


class TfidfIndex:
    """Belgelerin TF-IDF vektörleri; i. satır, i. belgenin birim uzunluklu vektörü."""

    def __init__(self, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, vocabulary: list[str]):
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.vocabulary = vocabulary
        self._postings: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._cache: tuple[int, np.ndarray] | None = None

    @classmethod
    def fit(cls, documents: Iterable[str], turkish: bool = False) -> "TfidfIndex":
        counts = [Counter(tokenize(doc, turkish)) for doc in documents]
        document_frequency = Counter(term for c in counts for term in c)
        vocabulary = sorted(document_frequency)
        term_ids = {term: i for i, term in enumerate(vocabulary)}
        n_docs = len(counts)
        idf = np.array([math.log(n_docs / document_frequency[term]) for term in vocabulary])

        indptr = np.zeros(n_docs + 1, dtype=np.int64)
        indices, data = [], []
        for i, c in enumerate(counts):
            ids = np.array([term_ids[term] for term in c], dtype=np.int32)
            tf = np.array(list(c.values()), dtype=np.float64)
            order = np.argsort(ids)
            ids, weights = ids[order], (1 + np.log(tf[order])) * idf[ids[order]]
            # Bütün belgelerde geçen terimlerin ağırlığı sıfırdır; saklamaya gerek yok
            ids, weights = ids[weights > 0], weights[weights > 0]
            norm = np.linalg.norm(weights)
            if norm > 0:
                weights /= norm
            indices.append(ids)
            data.append(weights)
            indptr[i + 1] = indptr[i] + len(ids)

        return cls(
            indptr,
            np.concatenate(indices) if indices else np.empty(0, dtype=np.int32),
            np.concatenate(data) if data else np.empty(0),
            vocabulary,
        )

    @property
    def n_documents(self) -> int:
        return len(self.indptr) - 1

    def _inverted_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Terim -> (belge, ağırlık) listeleri; ilk kullanımda bir kez kurulur."""
        if self._postings is None:
            docs = np.repeat(np.arange(self.n_documents, dtype=np.int32), np.diff(self.indptr))
            order = np.argsort(self.indices, kind="stable")
            pointers = np.zeros(len(self.vocabulary) + 1, dtype=np.int64)
            np.cumsum(np.bincount(self.indices, minlength=len(self.vocabulary)), out=pointers[1:])
            self._postings = (pointers, docs[order], self.data[order])
        return self._postings

    def similarities_to(self, target: int) -> np.ndarray:
        """Bütün belgelerin target ile kosinüs benzerliği.

        Yalnızca hedefin terimlerinin geçtiği belgeler taranır (ters indeks).
        Bir oyunun bütün adımları aynı hedefe sorulduğu için son sonuç saklanır.
        """
        if self._cache is None or self._cache[0] != target:
            pointers, posting_docs, posting_weights = self._inverted_index()
            start, end = self.indptr[target], self.indptr[target + 1]
            terms, weights = self.indices[start:end], self.data[start:end]
            starts = pointers[terms]
            lengths = pointers[terms + 1] - starts
            offsets = np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(int(lengths.sum()))
            products = posting_weights[offsets] * np.repeat(weights, lengths)
            self._cache = (target, np.bincount(posting_docs[offsets], weights=products, minlength=self.n_documents))
        return self._cache[1]

    def similarities(self, docs: np.ndarray, target: int) -> np.ndarray:
        """docs içindeki her belgenin target ile kosinüs benzerliği."""
        return self.similarities_to(target)[docs]

    def similarity(self, a: int, b: int) -> float:
        return float(self.similarities_to(b)[a])

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, indptr=self.indptr, indices=self.indices, data=self.data, vocabulary=np.array(self.vocabulary)
        )

    @classmethod
    def load(cls, path: Path) -> "TfidfIndex":
        with np.load(path) as f:
            return cls(f["indptr"], f["indices"], f["data"], f["vocabulary"].tolist())
