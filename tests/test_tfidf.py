import math

import numpy as np
import pytest

from tfidf import TfidfMatrix, TfidfModel, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World! 2007_Schools") == ["hello", "world", "2007", "schools"]


def test_tokenize_turkish_dotted_and_dotless_i():
    assert tokenize("IĞDIR İstanbul", turkish=True) == ["ığdır", "istanbul"]
    assert tokenize("IGDIR") == ["igdir"]


def test_tokenize_turkish_folds_circumflex():
    assert tokenize("Melâmîlik Kâğıt ÛMİT", turkish=True) == ["melamilik", "kağıt", "umit"]
    assert tokenize("Kâğıt") == ["kâğıt"]  # only with the Turkish rule


def test_weights_match_hand_computation():
    _, m = TfidfModel.fit_transform(["a a b", "b c", "c"])
    # idf: a = ln 3, b = c = ln 1.5; document 0: a -> (1 + ln 2) ln 3, b -> ln 1.5
    w_a, w_b = (1 + math.log(2)) * math.log(3), math.log(1.5)
    doc0_b = w_b / math.hypot(w_a, w_b)
    assert m.similarity(1, m, 2) == pytest.approx(1 / math.sqrt(2))
    assert m.similarity(0, m, 1) == pytest.approx(doc0_b / math.sqrt(2))
    assert m.similarity(0, m, 2) == pytest.approx(0.0)


def test_similarity_properties():
    docs = ["the cat sat on the mat", "the cat sat on the mat", "dogs bark loudly", "the end"]
    _, m = TfidfModel.fit_transform(docs)
    assert m.similarity(0, m, 0) == pytest.approx(1.0)
    assert m.similarity(0, m, 1) == pytest.approx(1.0)
    assert m.similarity(0, m, 2) == pytest.approx(0.0)
    assert m.similarity(0, m, 3) == pytest.approx(m.similarity(3, m, 0))


def test_terms_in_every_document_are_ignored():
    model, m = TfidfModel.fit_transform(["x a", "x b"])
    assert "x" in model.vocabulary
    assert m.similarity(0, m, 1) == pytest.approx(0.0)


def test_titles_and_intros_share_one_space():
    # Vocabulary and IDF are learned from the intros; titles are transformed with the same model
    intros = ["zebra is a striped horse of africa", "the lion hunts zebra", "tides follow the moon"]
    titles = ["Zebra", "Lion", "Tide"]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    title_vectors = model.transform(titles)
    assert title_vectors.n_terms == intro_vectors.n_terms == len(model.vocabulary)
    # The "Zebra" title is similar to both zebra intros; "Tide" is not in the vocabulary ("tides" is)
    assert title_vectors.similarity(0, intro_vectors, 1) > 0
    assert title_vectors.similarity(2, intro_vectors, 2) == pytest.approx(0.0)


def test_unknown_terms_are_skipped():
    model = TfidfModel.fit(["alpha beta", "beta gamma"])
    m = model.transform(["delta epsilon", "alpha delta"])
    assert m.row(0)[0].size == 0
    assert m.row(1)[0].tolist() == [model.vocabulary.index("alpha")]


def test_similarities_match_brute_force_cosine():
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(40)]
    docs = [" ".join(rng.choice(words, rng.integers(1, 30))) for _ in range(25)]
    model, m = TfidfModel.fit_transform(docs)
    queries = model.transform(docs[:5])
    dense = np.zeros((m.n_rows, m.n_terms))
    for d in range(m.n_rows):
        dense[d, m.row(d)[0]] = m.row(d)[1]
    for target in (0, 3, 4):
        expected = dense @ dense[target]  # the query documents are the same as the first 5 documents
        np.testing.assert_allclose(m.similarities_to(queries, target), expected, atol=1e-12)


def test_save_and_load_roundtrip(tmp_path):
    model, m = TfidfModel.fit_transform(["alpha beta", "beta gamma", "gamma delta"], turkish=True)
    model.save(tmp_path / "model.npz")
    m.save(tmp_path / "matrix.npz")
    loaded_model = TfidfModel.load(tmp_path / "model.npz")
    loaded = TfidfMatrix.load(tmp_path / "matrix.npz")
    assert loaded_model.vocabulary == model.vocabulary and loaded_model.turkish
    np.testing.assert_allclose(loaded.similarities_to(loaded, 1), m.similarities_to(m, 1))


def test_embedding_information_uses_cosine_to_target_intro():
    from information import EmbeddingInformation

    titles = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    intros = np.array([[0.0, 1.0], [1.0, 0.0], [0.8, 0.6]])
    info = EmbeddingInformation(titles, intros)
    # Target 1's intro is (1, 0): title score = title · target intro, intro score = intro · target intro
    np.testing.assert_allclose(info.title_scores(np.array([0, 2]), 1), [1.0, 0.6])
    np.testing.assert_allclose(info.intro_scores(np.array([0, 2]), 1), [0.0, 0.8])
