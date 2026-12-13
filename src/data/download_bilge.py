"""Downloads the Bilge-embedding-1B model (TÜBİTAK BİLGEM) into data/raw/models for a later embedding trial.

Model: https://huggingface.co/BILGEM-AI/Bilge-embedding-1B
- Turkish-first embedding model built on the BİLGE-1B decoder with bidirectional attention; 2048-dimensional,
  mean-pooled and L2-normalised embeddings (sentence-transformers format).
- About 2.6 GB: one model.safetensors file (BF16) plus tokenizer, configuration and pooling files.
- Gated: log in to Hugging Face and accept the Bilge Community License on the model page first, then run
  `hf auth login` once (or set HF_TOKEN). This script never asks for or stores a token itself.
- It needs trust_remote_code=True: the repository ships its own model code (modeling_llama_bidirect.py).
  The script only downloads that file; nothing from it runs here. Read it before loading the model.

Usage (from the project root):
    python -m data.download_bilge [--revision main]

The download resumes where it left off if interrupted. A revision (commit hash) can be pinned so that the
embeddings are reproducible even if the model is updated on the Hub.
"""
import argparse
import sys

from paths import RAW_DIR

REPO_ID = "BILGEM-AI/Bilge-embedding-1B"
MODEL_DIR = RAW_DIR / "models" / "Bilge-embedding-1B"
# Only what loading with sentence-transformers needs, plus the license files
ALLOW_PATTERNS = [
    "*.json", "*.py", "*.safetensors", "1_Pooling/*", "2_Normalize/*", "LICENSE", "NOTICE", "TRADEMARK.md",
    "README.md",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bilge-embedding-1B modelini data/raw/models altına indirir "
                                                 "(yaklaşık 2,6 GB; Hugging Face'te lisans onayı gerekir)")
    parser.add_argument("--revision", default="main",
                        help="dal ya da commit kimliği; tekrarlanabilirlik için bir commit kimliği verilebilir")
    args = parser.parse_args(argv)

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:
        sys.exit('huggingface_hub kurulu değil: pip install -e ".[embeddings]"')

    print(f"{REPO_ID} ({args.revision}) indiriliyor → {MODEL_DIR}")
    try:
        path = snapshot_download(REPO_ID, revision=args.revision, local_dir=MODEL_DIR,
                                 allow_patterns=ALLOW_PATTERNS)
    except GatedRepoError:
        sys.exit("Erişim reddedildi: model sayfasında (https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) lisansı "
                 "kabul edin ve 'hf auth login' ile oturum açın.")
    except RepositoryNotFoundError:
        sys.exit("Depo bulunamadı ya da erişim yok: oturum açtığınızdan emin olun ('hf auth login').")

    print(f"İndirildi: {path}")
    print("Model kendi kodunu getiriyor (trust_remote_code=True gerekir). Yüklemeden önce şu dosyayı okuyun:")
    print(f"  {MODEL_DIR / 'modeling_llama_bidirect.py'}")


if __name__ == "__main__":
    main()
