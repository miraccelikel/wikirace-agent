"""Loads graphs and text representations by name: wikispeedia and trwiki."""
from pathlib import Path

from graph import Graph
from information import EmbeddingInformation, Information, TfidfInformation
from paths import INTERIM_DIR

GRAPHS = ("wikispeedia", "trwiki")
# Representations the distance models are trained on (training.py loads all of them)
TEXTS = {"wikispeedia": ["tfidf"], "trwiki": ["tfidf", "multilingual", "berturk"]}
# Representations that can also be evaluated; the extras stay out of training so the stored models keep their
# features (bilge needs a separate model download)
EVAL_TEXTS = {"wikispeedia": TEXTS["wikispeedia"], "trwiki": [*TEXTS["trwiki"], "bilge"]}


def load_graph(name: str) -> tuple[Graph, list[str]]:
    """(graph, node names)."""
    if name == "wikispeedia":
        from data import wikispeedia

        return wikispeedia.build_graph()
    from data import trwiki_graph

    subgraph = trwiki_graph.Subgraph.load(trwiki_graph.SUBGRAPH_PATH)
    return subgraph.graph, subgraph.titles


def load_information(name: str, text: str, articles: list[str]) -> Information:
    """Text representation that provides the title and intro scores."""
    if text not in EVAL_TEXTS[name]:
        raise ValueError(f"{name} için metin temsili yok: {text} (seçenekler: {', '.join(EVAL_TEXTS[name])})")
    if name == "wikispeedia":
        from data import wikispeedia

        return TfidfInformation(*wikispeedia.load_title_intro_tfidf(articles))
    if text == "tfidf":
        from data import trwiki_texts

        return TfidfInformation(*trwiki_texts.load_title_intro_tfidf())
    from data import embeddings

    return EmbeddingInformation(*embeddings.load_embeddings(text))


def model_dir(name: str) -> Path:
    if name == "trwiki":
        from data.trwiki_graph import TRWIKI_INTERIM

        return TRWIKI_INTERIM / "models"
    return INTERIM_DIR / "wikispeedia" / "models"
