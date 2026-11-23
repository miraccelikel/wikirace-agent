import tarfile
from pathlib import Path

from paths import WIKISPEEDIA_DIR

# download.py downloads the archives into the folders they are extracted to
ARCHIVES = [
    WIKISPEEDIA_DIR / "wikispeedia_paths-and-graph.tar.gz",
    WIKISPEEDIA_DIR / "wikispeedia_articles_plaintext.tar.gz",
]


def extract(archive: Path, dest_dir: Path) -> None:
    if not archive.exists():
        raise FileNotFoundError(
            f"Arşiv bulunamadı: {archive}\nÖnce: python src/data/download.py wikispeedia"
        )

    # Both archives extract into the same folder, so checking "is the folder empty?" is not enough;
    # we keep a separate marker file for each archive.
    marker = dest_dir / f".{archive.name}.extracted"
    if marker.exists():
        print(f"Zaten açılmış, atlanıyor: {archive.name}")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        # filter="data": blocks paths that try to write outside the target folder
        tar.extractall(dest_dir, members=members, filter="data")

    marker.touch()
    print(f"Açıldı: {archive.name} ({len(members)} öğe) -> {dest_dir}")


if __name__ == "__main__":
    for archive in ARCHIVES:
        extract(archive, WIKISPEEDIA_DIR)
