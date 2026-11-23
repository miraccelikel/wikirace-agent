"""Title and intro embeddings of the Turkish subgraph (Phase 3, item 4).

Two off-the-shelf sentence-transformers models are used as is (no fine-tuning):

- multilingual: paraphrase-multilingual-MiniLM-L12-v2 (multilingual, 384 dimensions)
- berturk: emrecan/bert-base-turkish-cased-mean-nli-stsb-tr (BERTurk-based, 768 dimensions)

Embeddings are computed once and stored as float32; rows have unit length, so cosine
similarity is a dot product. Intro texts longer than the model's token limit are
truncated; the first sentences of an intro describe the article best.
"""
import sys
import time
from pathlib import Path

import numpy as np

from data.trwiki_graph import TRWIKI_INTERIM
from data.trwiki_texts import load_texts

MODELS = {
    "multilingual": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "berturk": "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr",
}
LEVELS = ("title", "intro")
BATCH_SIZE = 64


def embedding_path(model: str, level: str) -> Path:
    return TRWIKI_INTERIM / f"{level}_{model}.npy"


def load_embeddings(model: str) -> tuple[np.ndarray, np.ndarray]:
    """(title, intro) embeddings in the subgraph's node order."""
    return tuple(np.load(embedding_path(model, level)) for level in LEVELS)


def compute(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # only needed while computing embeddings

    encoder = SentenceTransformer(model_name, device="cpu")
    vectors = encoder.encode(
        texts, batch_size=BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True
    )
    return vectors.astype(np.float32)


def main(models: list[str]) -> None:
    titles, intros = load_texts()
    texts = {"title": titles, "intro": intros}
    for model in models:
        for level in LEVELS:
            path = embedding_path(model, level)
            if path.exists():
                print(f"Zaten mevcut: {path.name}")
                continue
            started = time.perf_counter()
            vectors = compute(texts[level], MODELS[model])
            np.save(path, vectors)
            print(f"{path.name}: {vectors.shape}, {time.perf_counter() - started:.0f} sn", flush=True)


if __name__ == "__main__":
    # Usage: python -m data.embeddings [multilingual] [berturk]
    main(sys.argv[1:] or list(MODELS))
