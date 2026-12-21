import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not (PROJECT_ROOT / "src" / "wikirace").is_dir():
    PROJECT_ROOT = Path.cwd()

# The data folder can be moved outside the repository with WIKIRACE_DATA_DIR
DATA_DIR = Path(os.environ.get("WIKIRACE_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
WIKISPEEDIA_DIR = RAW_DIR / "wikispeedia"
