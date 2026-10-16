from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WIKISPEEDIA_DIR = PROJECT_ROOT / "data" / "raw" / "wikispeedia"

PREVIEW_LINES = 15        # her dosyadan gösterilecek satır sayısı
SAMPLE_LINES = 5          # kalabalık klasörlerdeki örnek dosya için
MAX_LINE_CHARS = 200      # mesafe matrisi gibi çok uzun satırları kırp
BIG_DIR_THRESHOLD = 50    # bundan fazla dosyası olan klasör özetlenir
TEXT_SUFFIXES = {".tsv", ".txt"}


def human_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def preview(path: Path, n_lines: int) -> None:
    with path.open(encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            line = line.rstrip("\n")
            if len(line) > MAX_LINE_CHARS:
                extra = len(line) - MAX_LINE_CHARS
                line = f"{line[:MAX_LINE_CHARS]} ... (+{extra} karakter)"
            print(f"    {line}")


def main() -> None:
    if not WIKISPEEDIA_DIR.exists():
        raise SystemExit(f"Klasör yok: {WIKISPEEDIA_DIR}\nÖnce extract.py'yi çalıştır.")

    files = sorted(
        p for p in WIKISPEEDIA_DIR.rglob("*")
        if p.is_file() and not p.name.startswith(".")  # işaret dosyalarını atla
    )

    by_dir: dict[Path, list[Path]] = defaultdict(list)
    for p in files:
        by_dir[p.parent].append(p)

    for directory, dir_files in by_dir.items():
        rel_dir = directory.relative_to(WIKISPEEDIA_DIR)

        # Binlerce madde dosyası olan klasörü tek tek listeleme, özetle
        if len(dir_files) > BIG_DIR_THRESHOLD:
            total = sum(f.stat().st_size for f in dir_files)
            print(f"\n=== {rel_dir}/  ->  {len(dir_files)} dosya, toplam {human_size(total)} ===")
            sample = dir_files[0]
            print(f"  Örnek dosya: {sample.name}")
            preview(sample, SAMPLE_LINES)
            continue

        for p in dir_files:
            rel = p.relative_to(WIKISPEEDIA_DIR)
            print(f"\n=== {rel}  ({human_size(p.stat().st_size)}) ===")
            if p.suffix in TEXT_SUFFIXES:
                preview(p, PREVIEW_LINES)


if __name__ == "__main__":
    main()