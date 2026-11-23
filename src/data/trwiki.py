import os
from pathlib import Path

from paths import RAW_DIR

# The agent works on a fixed snapshot; "latest" changes every month, so the
# dump date is pinned to keep results reproducible.
DUMP_DATE = "20261001"
TRWIKI_DIR = RAW_DIR / "trwiki" / DUMP_DATE  # same as download.py: each dump date in its own folder

OFFICIAL_DUMPS = "https://dumps.wikimedia.org"
# If the main server is slow, one of the official mirrors can be given, e.g.
# WIKIRACE_DUMP_MIRROR=https://ftp.acc.umu.se/mirror/wikimedia.org/dumps
# Files are always verified against the SHA-1 sums on the main server.
DUMP_BASE_URL = os.environ.get("WIKIRACE_DUMP_MIRROR", OFFICIAL_DUMPS).rstrip("/")

MAIN_NAMESPACE = 0

# Tables used and the columns read from each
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
    """Article texts (pages-articles): for lead sections and text features."""
    return TRWIKI_DIR / f"trwiki-{DUMP_DATE}-pages-articles.xml.bz2"
