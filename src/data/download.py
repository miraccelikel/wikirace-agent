"""Downloads the Wikispeedia and Turkish Wikipedia dumps into data/raw.

Usage (from the project root):
    python src/data/download.py wikispeedia
    python src/data/download.py trwiki --date 20261001
"""
import argparse
import hashlib
import os
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not (PROJECT_ROOT / "src" / "wikirace").is_dir():
    PROJECT_ROOT = Path.cwd()
RAW_DIR = Path(os.environ.get("WIKIRACE_DATA_DIR", PROJECT_ROOT / "data")) / "raw"

CONTACT = os.environ.get("WIKIRACE_CONTACT", "iletisim-belirtilmedi")
USER_AGENT = f"WikiraceAgent/0.1 ({CONTACT})"

MAX_RETRIES = 5
CHUNK = 1024 * 1024  # 1 MB

WIKISPEEDIA = [
    "https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz",
    "https://snap.stanford.edu/data/wikispeedia/wikispeedia_articles_plaintext.tar.gz",
]

TRWIKI_DATE = "20261001"  # a completed dump date; can also be given with --date
TRWIKI_FILES = [
    "page.sql.gz",
    "redirect.sql.gz",
    "linktarget.sql.gz",
    "pagelinks.sql.gz",
    "pages-articles.xml.bz2",  # largest file last
]


def download(url: str, dest_dir: Path) -> Path:
    """Downloads the file at the URL into dest_dir; resumes where it left off if interrupted."""
    filename = Path(unquote(urlparse(url).path)).name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    if dest_path.exists():
        print(f"Zaten mevcut, atlanıyor: {filename}")
        return dest_path

    for attempt in range(1, MAX_RETRIES + 1):
        resume_from = temp_path.stat().st_size if temp_path.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if resume_from:
            headers["Range"] = f"bytes={resume_from}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=(10, 120)) as response:
                # if the .part is already complete the server returns 416: treat the file as done
                if resume_from and response.status_code == 416:
                    temp_path.replace(dest_path)
                    print(f"Önceki indirme zaten tamamlanmış: {filename}")
                    return dest_path

                response.raise_for_status()
                length = int(response.headers.get("Content-Length", 0))

                if resume_from and response.status_code == 206:
                    mode, total_size = "ab", resume_from + length  # resume
                    print(f"Devam ediliyor: {filename} ({resume_from / CHUNK:.1f} MB'tan)")
                else:
                    mode, resume_from, total_size = "wb", 0, length  # from scratch

                downloaded = resume_from
                with temp_path.open(mode) as file:
                    for chunk in response.iter_content(chunk_size=CHUNK):
                        if chunk:
                            file.write(chunk)
                            downloaded += len(chunk)

            if total_size and downloaded != total_size:
                temp_path.unlink(missing_ok=True)  # size mismatch: the file cannot be trusted
                raise IOError(f"Eksik indirme: {downloaded} / {total_size} bayt ({filename})")

            temp_path.replace(dest_path)
            print(f"İndirme tamamlandı: {filename} ({downloaded / CHUNK:.2f} MB)")
            return dest_path

        except requests.exceptions.RequestException as e:
            # Network error: the .part stays and the next attempt resumes from it
            if attempt == MAX_RETRIES:
                raise
            wait = 2 ** attempt
            print(f"Ağ hatası ({e.__class__.__name__}), {wait} sn sonra tekrar "
                  f"deneniyor ({attempt}/{MAX_RETRIES})...")
            time.sleep(wait)

    raise RuntimeError("buraya ulaşılmamalı")


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def load_checksums(path: Path) -> dict[str, str]:
    """Wikimedia's sha1sums file: each line is 'hash  file_name'."""
    checksums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            digest, name = parts
            checksums[name] = digest
    return checksums


def verify(path: Path, checksums: dict[str, str]) -> None:
    """Compares the SHA-1 with the published value; leaves a marker file for verified files."""
    marker = path.with_name(f".{path.name}.verified")
    if marker.exists():
        return  # do not rehash a multi-gigabyte file on every run
    if path.name not in checksums:
        raise KeyError(f"sha1sums dosyasında {path.name} yok; döküm tarihini kontrol et")

    print(f"Doğrulanıyor: {path.name} ...")
    if sha1_of(path) != checksums[path.name]:
        path.unlink()
        raise IOError(f"Sağlama toplamı tutmadı, dosya silindi: {path.name}")
    marker.touch()
    print(f"Doğrulandı: {path.name}")


def download_wikispeedia() -> None:
    for url in WIKISPEEDIA:
        download(url, RAW_DIR / "wikispeedia")


def download_trwiki(date: str) -> None:
    if not date.isdigit() or len(date) != 8:
        raise SystemExit(f"Geçersiz döküm tarihi: {date!r} (YYYYMMDD olmalı)")

    base = f"https://dumps.wikimedia.org/trwiki/{date}"
    dest = RAW_DIR / "trwiki" / date

    sums_path = download(f"{base}/trwiki-{date}-sha1sums.txt", dest)
    checksums = load_checksums(sums_path)

    for name in TRWIKI_FILES:
        path = download(f"{base}/trwiki-{date}-{name}", dest)
        verify(path, checksums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wikirace veri setlerini indirir")
    parser.add_argument("dataset", choices=["wikispeedia", "trwiki"])
    parser.add_argument("--date", default=TRWIKI_DATE, help="trwiki döküm tarihi (YYYYMMDD)")
    args = parser.parse_args()

    if args.dataset == "wikispeedia":
        download_wikispeedia()
    else:
        download_trwiki(args.date)
