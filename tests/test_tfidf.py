import math

import numpy as np
import pytest

from wikirace.tfidf import TfidfIndex, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World! 2007_Schools") == ["hello", "world", "2007", "schools"]


def test_tokenize_turkish_dotted_and_dotless_i():
    assert tokenize("IĞDIR İstanbul", turkish=True) == ["ığdır", "istanbul"]
    assert tokenize("IGDIR") == ["igdir"]


def test_weights_match_hand_computation():
    index = TfidfIndex.fit(["a a b", "b c", "c"])
    # idf: a = ln 3, b = c = ln 1.5; belge 0: a -> (1 + ln 2) ln 3, b -> ln 1.5
    w_a, w_b = (1 + math.log(2)) * math.log(3), math.log(1.5)
    doc0_b = w_b / math.hypot(w_a, w_b)
    assert index.similarity(1, 2) == pytest.approx(1 / math.sqrt(2))
    assert index.similarity(0, 1) == pytest.approx(doc0_b / math.sqrt(2))
    assert index.similarity(0, 2) == pytest.approx(0.0)


def test_similarity_properties():
    docs = ["the cat sat on the mat", "the cat sat on the mat", "dogs bark loudly", "the end"]
    index = TfidfIndex.fit(docs)
    assert index.similarity(0, 0) == pytest.approx(1.0)
    assert index.similarity(0, 1) == pytest.approx(1.0)
    assert index.similarity(0, 2) == pytest.approx(0.0)
    assert index.similarity(0, 3) == pytest.approx(index.similarity(3, 0))


def test_terms_in_every_document_are_ignored():
    index = TfidfIndex.fit(["x a", "x b"])
    assert "x" in index.vocabulary
    assert index.similarity(0, 1) == pytest.approx(0.0)


def test_similarities_match_brute_force_cosine():
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(40)]
    docs = [" ".join(rng.choice(words, rng.integers(1, 30))) for _ in range(25)]
    index = TfidfIndex.fit(docs)
    dense = np.zeros((index.n_documents, len(index.vocabulary)))
    for d in range(index.n_documents):
        start, end = index.indptr[d], index.indptr[d + 1]
        dense[d, index.indices[start:end]] = index.data[start:end]
    for target in (0, 7, 24):
        np.testing.assert_allclose(index.similarities(np.arange(25), target), dense @ dense[target], atol=1e-12)


def test_save_and_load_roundtrip(tmp_path):
    index = TfidfIndex.fit(["alpha beta", "beta gamma", "gamma delta"])
    index.save(tmp_path / "tfidf.npz")
    loaded = TfidfIndex.load(tmp_path / "tfidf.npz")
    assert loaded.vocabulary == index.vocabulary
    np.testing.assert_allclose(loaded.similarities(np.arange(3), 1), index.similarities(np.arange(3), 1))
