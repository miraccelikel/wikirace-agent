import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse, unquote

import requests

from trwiki import TABLES, checksums_url, dump_path, dump_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# YENİ: iletişim adresi koddan değil ortam değişkeninden okunuyor
CONTACT = os.environ.get("WIKIRACE_CONTACT", "iletisim-belirtilmedi")
USER_AGENT = f"WikiraceAgent/0.1 ({CONTACT})"

MAX_FAILED_ATTEMPTS = 10  # art arda hiç ilerleyemeyen deneme sınırı
RETRY_DELAY = 5           # kopmadan sonra yeniden denemeden önce beklenecek saniye
PARALLEL_DOWNLOADS = 3

WIKISPEEDIA = [
    "https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz",
    "https://snap.stanford.edu/data/wikispeedia/wikispeedia_articles_plaintext.tar.gz",
]

TRWIKI = [dump_url(table) for table in TABLES]

DATASETS = {"wikispeedia": WIKISPEEDIA, "trwiki": TRWIKI}


class IncompleteDownload(IOError):
    pass


# Bağlantının kopması, zaman aşımı ve yarıda kesilen yanıt: kaldığı yerden denenir.
# HTTP hataları (ör. 404) yeniden denenmez.
RETRYABLE_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    IncompleteDownload,
)


def _fetch(url: str, temp_path: Path, filename: str) -> int:
    """URL'yi temp_path'e indirir; yarım kalmış dosya varsa kaldığı yerden sürdürür."""
    offset = temp_path.stat().st_size if temp_path.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    # stream=True ile parça parça indir
    with requests.get(url, headers=headers, stream=True, timeout=(10, 60)) as response:
        response.raise_for_status()
        if response.status_code != 206:  # sunucu kaldığı yerden vermedi: baştan başla
            offset = 0

        length = int(response.headers.get("Content-Length", 0))
        total_size = offset + length if length else 0
        downloaded = offset
        next_report = 0.1

        with temp_path.open("ab" if offset else "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)
                    # Yavaş bağlantıda ilerlemeyi %10'luk adımlarla göster
                    if total_size and downloaded / total_size >= next_report:
                        print(f"  {filename}: %{100 * downloaded // total_size}", flush=True)
                        next_report = downloaded / total_size + 0.1

    # Sunucunun bildirdiği boyutla karşılaştır
    if total_size and downloaded != total_size:
        raise IncompleteDownload(f"Eksik indirme: {downloaded} / {total_size} bayt ({filename})")
    return downloaded


def download(url: str, dest_dir: Path) -> Path:
    # 1. Hedef dosya yolunu URL'den çıkar
    filename = Path(unquote(urlparse(url).path)).name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename

    # 2. Dosya zaten varsa indirmeyi atla
    if dest_path.exists():
        print(f"Dosya zaten mevcut, atlanıyor: {dest_path}")
        return dest_path

    # Yarım dosya .part olarak kalır, nihai dosya gibi görünmez; bağlantı
    # koptuğunda bir sonraki deneme (ya da çalıştırma) kaldığı yerden sürer.
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    failures = 0
    while True:
        before = temp_path.stat().st_size if temp_path.exists() else 0
        try:
            downloaded = _fetch(url, temp_path, filename)
            break
        except RETRYABLE_ERRORS as error:
            # Kopana kadar ilerleme kaydeden denemeler sayılmaz; yalnızca art arda
            # hiç ilerleyemeyen denemeler sınıra takılır.
            after = temp_path.stat().st_size if temp_path.exists() else 0
            failures = 0 if after > before else failures + 1
            print(f"  {filename}: bağlantı koptu, sürdürülüyor ({error})", flush=True)
            if failures >= MAX_FAILED_ATTEMPTS:
                raise IOError(f"İndirilemedi, {failures} deneme ilerlemedi: {url}") from error
            time.sleep(RETRY_DELAY)

    # 3. İndirilen boyutu ekrana yazdır
    print(f"İndirme tamamlandı: {filename} ({downloaded / (1024 * 1024):.2f} MB)", flush=True)

    # İndirme tamamlanınca geçici dosyayı asıl dosyaya taşı
    temp_path.replace(dest_path)
    return dest_path


def verify_trwiki() -> None:
    """Türkçe döküm dosyalarını ana sunucunun yayımladığı SHA-1 özetleriyle doğrular.

    Dosyalar bir aynadan indirilmiş olsa da özetler her zaman ana sunucudan alınır.
    Özeti tutmayan dosya silinir ki bir sonraki çalıştırma onu yeniden indirsin.
    """
    response = requests.get(checksums_url(), headers={"User-Agent": USER_AGENT}, timeout=(10, 60))
    response.raise_for_status()
    expected = {name: digest for digest, name in (line.split() for line in response.text.splitlines() if line)}

    for table in TABLES:
        path = dump_path(table)
        sha1 = hashlib.sha1()
        with path.open("rb") as file:
            while block := file.read(1024 * 1024):
                sha1.update(block)
        if sha1.hexdigest() != expected.get(path.name):
            path.unlink()
            raise SystemExit(f"SHA-1 tutmadı, dosya silindi: {path.name}")
        print(f"SHA-1 doğrulandı: {path.name}")


if __name__ == "__main__":
    # Kullanım: python src/data/download.py [wikispeedia|trwiki]
    name = sys.argv[1] if len(sys.argv) > 1 else "wikispeedia"
    if name not in DATASETS:
        raise SystemExit(f"Bilinmeyen veri seti: {name} (seçenekler: {', '.join(DATASETS)})")
    # Dosyalar aynı anda indirilir; sunucuları yormamak için bağlantı sayısı sınırlı
    with ThreadPoolExecutor(max_workers=PARALLEL_DOWNLOADS) as pool:
        list(pool.map(lambda url: download(url, RAW_DIR / name), DATASETS[name]))
    if name == "trwiki":
        verify_trwiki()