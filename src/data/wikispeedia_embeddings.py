"""Prepare semantic features for the Wikispeedia Algorithm 1 benchmark."""
import hashlib

import numpy as np

from data import wikispeedia
from data.embeddings import MODELS, EmbeddingModel, compute, device
from paths import INTERIM_DIR

ENCODERS = {"minilm": MODELS["multilingual"],
            "e5": EmbeddingModel("intfloat/multilingual-e5-base", max_seq_length=256, batch_size=32)}


def vector_path(name, articles):
    digest = hashlib.sha256("\n".join(articles).encode()).hexdigest()[:16]
    return INTERIM_DIR / f"wikispeedia_{name}_{digest}.npy"


def main():
    _, articles = wikispeedia.build_graph()
    texts = [f"{wikispeedia.display_title(a)}. {wikispeedia.extract_intro(wikispeedia.read_text(a))}" for a in articles]
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in ENCODERS.items():
        path = vector_path(name, articles)
        if path.exists():
            print(f"Already cached: {path.name}")
            continue
        inputs = ["query: " + text for text in texts] if name == "e5" else texts
        vectors = compute(inputs, model, device())
        if not np.isfinite(vectors).all():
            raise ValueError(f"Non-finite vectors for {name}")
        temporary = path.with_suffix(".tmp.npy")
        np.save(temporary, vectors)
        temporary.replace(path)
        print(f"Saved {name}: {vectors.shape}", flush=True)


if __name__ == "__main__":
    main()
