import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
WIKISPEEDIA_DIR = RAW_DIR / "wikispeedia"

# download.py arşivleri açılacakları klasöre indirir
ARCHIVES = [
    WIKISPEEDIA_DIR / "wikispeedia_paths-and-graph.tar.gz",
    WIKISPEEDIA_DIR / "wikispeedia_articles_plaintext.tar.gz",
]


def extract(archive: Path, dest_dir: Path) -> None:
    if not archive.exists():
        raise FileNotFoundError(
            f"Arşiv bulunamadı: {archive}\nÖnce download.py'yi çalıştır."
        )

    # İki arşiv aynı klasöre açıldığı için "klasör dolu mu?" kontrolü yetmez;
    # her arşiv için ayrı bir işaret dosyası tutuyoruz.
    marker = dest_dir / f".{archive.name}.extracted"
    if marker.exists():
        print(f"Zaten açılmış, atlanıyor: {archive.name}")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        # filter="data": hedef klasörün dışına yazmaya çalışan yolları engeller
        tar.extractall(dest_dir, members=members, filter="data")

    marker.touch()
    print(f"Açıldı: {archive.name} ({len(members)} öğe) -> {dest_dir}")


if __name__ == "__main__":
    for archive in ARCHIVES:
        extract(archive, WIKISPEEDIA_DIR)