from itertools import islice

from wikirace.data.sqldump import iter_rows, read_columns
from wikirace.data.trwiki import REQUIRED_COLUMNS, TABLES, dump_path, missing_dumps

SAMPLE_ROWS = 5           # her tablodan gösterilecek satır sayısı
MAX_VALUE_CHARS = 60      # uzun metin değerlerini kırp


def human_size(n_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def short(value) -> str:
    text = repr(value)
    return text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + "..."


def main() -> None:
    missing = missing_dumps()
    if missing:
        listed = "\n".join(f"  {p}" for p in missing)
        raise SystemExit(f"Eksik döküm dosyaları:\n{listed}\nÖnce: python -m wikirace.data.download trwiki")

    ok = True
    for table in TABLES:
        path = dump_path(table)
        columns = read_columns(path)
        absent = [c for c in REQUIRED_COLUMNS[table] if c not in columns]
        ok &= not absent

        print(f"\n=== {path.name}  ({human_size(path.stat().st_size)}) ===")
        print(f"  Sütunlar: {', '.join(columns)}")
        print(f"  Gerekli sütunlar: {'tamam' if not absent else f'EKSİK {absent}'}")
        for row in islice(iter_rows(path), SAMPLE_ROWS):
            print("    " + ", ".join(f"{c}={short(v)}" for c, v in zip(columns, row, strict=True)))

    if not ok:
        raise SystemExit("\nDöküm biçimi beklenenden farklı; ayrıştırıcı güncellenmeli.")


if __name__ == "__main__":
    main()
