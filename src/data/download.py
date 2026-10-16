import os
from pathlib import Path
from urllib.parse import urlparse, unquote

import requests

RAW_DIR = Path("../../data/raw/wikispeedia")

# YENİ: iletişim adresi koddan değil ortam değişkeninden okunuyor
CONTACT = os.environ.get("WIKIRACE_CONTACT", "iletisim-belirtilmedi")
USER_AGENT = f"WikiraceAgent/0.1 ({CONTACT})"

WIKISPEEDIA = [
    "https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz",
    "https://snap.stanford.edu/data/wikispeedia/wikispeedia_articles_plaintext.tar.gz",
]


def download(url: str, dest_dir: Path) -> Path:
    # 1. Hedef dosya yolunu URL'den çıkar
    filename = Path(unquote(urlparse(url).path)).name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename

    # 2. Dosya zaten varsa indirmeyi atla
    if dest_path.exists():
        print(f"Dosya zaten mevcut, atlanıyor: {dest_path}")
        return dest_path

    headers = {"User-Agent": USER_AGENT}
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    try:
        # 3. stream=True ile parça parça indir
        with requests.get(
            url,
            headers=headers,
            stream=True,
            timeout=(10, 60),
        ) as response:
            response.raise_for_status()

            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0

            with temp_path.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)
                        downloaded += len(chunk)

            # YENİ: sunucunun bildirdiği boyutla karşılaştır
            if total_size and downloaded != total_size:
                raise IOError(
                    f"Eksik indirme: {downloaded} / {total_size} bayt ({filename})"
                )

            # 4. İndirilen boyutu ekrana yazdır
            size_mb = downloaded / (1024 * 1024)
            print(f"İndirme tamamlandı: {filename} ({size_mb:.2f} MB)")

        # İndirme tamamlanınca geçici dosyayı asıl dosyaya taşı
        temp_path.replace(dest_path)
        return dest_path

    except Exception:
        # Başarısız indirmede eksik dosyayı nihai dosya gibi bırakma
        temp_path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    for url in WIKISPEEDIA:
        download(url, RAW_DIR)