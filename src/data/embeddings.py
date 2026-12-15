"""Title and intro embeddings of the Turkish subgraph (Phase 3, item 4).

Off-the-shelf sentence-transformers models are used as is (no fine-tuning):

- multilingual: paraphrase-multilingual-MiniLM-L12-v2 (multilingual, 384 dimensions)
- berturk: emrecan/bert-base-turkish-cased-mean-nli-stsb-tr (BERTurk-based, 768 dimensions)
- bilge: BILGEM-AI/Bilge-embedding-1B (Turkish-first, 2048 dimensions), loaded from the local copy that
  python -m data.download_bilge downloads. It runs the repository's own model code (trust_remote_code)
  and is used with its "sts" instruction on both sides, since title and intro scores compare texts of the
  same kind. Inputs are capped at 512 tokens (about 5% of intros are longer).

Embeddings are computed once and stored as float32; rows have unit length, so cosine
similarity is a dot product. A GPU is used when torch sees one. Intro texts longer than the model's token limit are
truncated; the first sentences of an intro describe the article best.
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.download_bilge import MODEL_DIR as BILGE_DIR
from data.trwiki_graph import TRWIKI_INTERIM
from data.trwiki_texts import load_texts


@dataclass(frozen=True)
class EmbeddingModel:
    """How a sentence-transformers model is loaded and called."""

    source: str  # Hugging Face name or local folder
    prompt_name: str | None = None  # instruction from the model's own prompt list, applied to every text
    trust_remote_code: bool = False
    max_seq_length: int | None = None  # None keeps the model's own limit
    batch_size: int = 64
    gpu_dtype: str | None = None  # weight type on the GPU (e.g. "bfloat16"); on the CPU float32 is used


MODELS = {
    "multilingual": EmbeddingModel("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
    "berturk": EmbeddingModel("emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"),
    "bilge": EmbeddingModel(str(BILGE_DIR), prompt_name="sts", trust_remote_code=True, max_seq_length=512,
                            batch_size=16, gpu_dtype="bfloat16"),
}
LEVELS = ("title", "intro")


def embedding_path(model: str, level: str) -> Path:
    return TRWIKI_INTERIM / f"{level}_{model}.npy"


def load_embeddings(model: str) -> tuple[np.ndarray, np.ndarray]:
    """(title, intro) embeddings in the subgraph's node order."""
    return tuple(np.load(embedding_path(model, level)) for level in LEVELS)


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def compute(texts: list[str], model: EmbeddingModel, device: str = "cpu") -> np.ndarray:
    if model.trust_remote_code and not Path(model.source).is_dir():
        sys.exit(f"Model klasörü yok: {model.source} (önce: python -m data.download_bilge)")
    # Imported after the check so that a missing model folder is reported without the embeddings extra
    from sentence_transformers import SentenceTransformer  # only needed while computing embeddings

    model_kwargs = {"dtype": model.gpu_dtype} if device == "cuda" and model.gpu_dtype else {}
    encoder = SentenceTransformer(model.source, device=device, trust_remote_code=model.trust_remote_code,
                                  model_kwargs=model_kwargs)
    if model.max_seq_length is not None:
        encoder.max_seq_length = model.max_seq_length
    vectors = encoder.encode(
        texts, batch_size=model.batch_size, prompt_name=model.prompt_name, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    )
    vectors = vectors.astype(np.float32)
    # Normalised again in float32: in bfloat16 the model's own normalisation leaves lengths off by ~0.3%
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def main(models: list[str]) -> None:
    unknown = [model for model in models if model not in MODELS]
    if unknown:
        sys.exit(f"Bilinmeyen model: {', '.join(unknown)} (seçenekler: {', '.join(MODELS)})")
    titles, intros = load_texts()
    texts = {"title": titles, "intro": intros}
    where = device()
    print(f"Cihaz: {where}")
    for model in models:
        for level in LEVELS:
            path = embedding_path(model, level)
            if path.exists():
                print(f"Zaten mevcut: {path.name}")
                continue
            started = time.perf_counter()
            vectors = compute(texts[level], MODELS[model], where)
            np.save(path, vectors)
            print(f"{path.name}: {vectors.shape}, {time.perf_counter() - started:.0f} sn", flush=True)


if __name__ == "__main__":
    # Usage: python -m data.embeddings [multilingual] [berturk] [bilge]
    # Without arguments the two small models are computed; bilge needs a separate download and is opt-in
    main(sys.argv[1:] or ["multilingual", "berturk"])
