"""Türkçe alt grafın başlık ve giriş gömmeleri (3. aşama, 4. madde).

İki hazır sentence-transformers modeli olduğu gibi (ince ayarsız) kullanılır:

- multilingual: paraphrase-multilingual-MiniLM-L12-v2 (çok dilli, 384 boyut)
- berturk: emrecan/bert-base-turkish-cased-mean-nli-stsb-tr (BERTurk tabanlı, 768 boyut)

Gömmeler bir kez hesaplanıp float32 olarak saklanır; satırlar birim uzunluktadır,
böylece kosinüs benzerliği iç çarpımdır. Modelin en fazla token sınırını aşan
giriş metinleri kırpılır; girişin ilk cümleleri maddeyi en iyi tanımlayan kısımdır.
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
    """(başlık, giriş) gömmeleri, alt grafın düğüm sırasıyla."""
    return tuple(np.load(embedding_path(model, level)) for level in LEVELS)


def compute(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # yalnızca gömme hesaplanırken gerekli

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
    # Kullanım: python -m data.embeddings [multilingual] [berturk]
    main(sys.argv[1:] or list(MODELS))
