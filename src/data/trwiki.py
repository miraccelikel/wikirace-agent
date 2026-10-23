import os
from pathlib import Path

from paths import RAW_DIR

# Ajan sabit bir anlık görüntüde çalışır; "latest" her ay değiştiği için
# sonuçlar tekrarlanabilir olsun diye döküm tarihi sabitlenir.
DUMP_DATE = "20261001"
TRWIKI_DIR = RAW_DIR / "trwiki" / DUMP_DATE  # download.py ile aynı: her döküm tarihi kendi klasöründe

OFFICIAL_DUMPS = "https://dumps.wikimedia.org"
# Ana sunucu yavaşsa resmî aynalardan biri verilebilir, ör.
# WIKIRACE_DUMP_MIRROR=https://ftp.acc.umu.se/mirror/wikimedia.org/dumps
# Dosyalar her durumda ana sunucudaki SHA-1 özetleriyle doğrulanır.
DUMP_BASE_URL = os.environ.get("WIKIRACE_DUMP_MIRROR", OFFICIAL_DUMPS).rstrip("/")

MAIN_NAMESPACE = 0

# Kullanılan tablolar ve her birinden okunan sütunlar
REQUIRED_COLUMNS = {
    "page": ["page_id", "page_namespace", "page_title", "page_is_redirect"],
    "linktarget": ["lt_id", "lt_namespace", "lt_title"],
    "pagelinks": ["pl_from", "pl_from_namespace", "pl_target_id"],
    "redirect": ["rd_from", "rd_namespace", "rd_title", "rd_interwiki"],
}
TABLES = list(REQUIRED_COLUMNS)


def dump_name(table: str) -> str:
    return f"trwiki-{DUMP_DATE}-{table}.sql.gz"


def dump_url(table: str) -> str:
    return f"{DUMP_BASE_URL}/trwiki/{DUMP_DATE}/{dump_name(table)}"


def checksums_url() -> str:
    return f"{OFFICIAL_DUMPS}/trwiki/{DUMP_DATE}/trwiki-{DUMP_DATE}-sha1sums.txt"


def dump_path(table: str) -> Path:
    return TRWIKI_DIR / dump_name(table)


def missing_dumps() -> list[Path]:
    return [dump_path(t) for t in TABLES if not dump_path(t).exists()]


def article_dump_path() -> Path:
    """Madde metinleri (pages-articles): giriş bölümleri ve metin özellikleri için."""
    return TRWIKI_DIR / f"trwiki-{DUMP_DATE}-pages-articles.xml.bz2"
