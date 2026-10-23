import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Veri klasörü depo dışında tutulmak istenirse WIKIRACE_DATA_DIR ile değiştirilebilir
DATA_DIR = Path(os.environ.get("WIKIRACE_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
WIKISPEEDIA_DIR = RAW_DIR / "wikispeedia"
