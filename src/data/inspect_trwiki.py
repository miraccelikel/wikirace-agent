from itertools import islice

from data.articles import iter_pages
from data.sqldump import iter_rows, read_columns
from data.trwiki import MAIN_NAMESPACE, REQUIRED_COLUMNS, TABLES, article_dump_path, dump_path, missing_dumps

SAMPLE_ROWS = 5           # her tablodan gösterilecek satır sayısı
MAX_VALUE_CHARS = 60      # uzun metin değerlerini kırp
CHECK_PAGES = 2000        # page tablosuyla karşılaştırılacak döküm sayfası sayısı


def human_size(n_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def short(value) -> str:
    text = repr(value)
    return text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + "..."


def inspect_articles() -> bool:
    """Madde metni dökümünün ilk sayfalarını page tablosuyla karşılaştırır.

    Aynı sayfa numarasında aynı ad alanı, aynı başlık ve aynı yönlendirme
    durumu beklenir. Ana ad alanındaki ilk birkaç maddenin metni de gösterilir.
    """
    path = article_dump_path()
    print(f"\n=== {path.name}  ({human_size(path.stat().st_size)}) ===")
    sample = list(islice(iter_pages(path), CHECK_PAGES))
    articles = [page for page in sample if page.namespace == MAIN_NAMESPACE and page.redirect is None]
    for page in articles[:SAMPLE_ROWS]:
        start = " ".join(page.text.split())[: 2 * MAX_VALUE_CHARS]
        print(f"    id={page.id}, başlık={page.title!r}, {len(page.text)} karakter: {start}...")

    by_id = {page.id: page for page in sample}
    last_id = max(by_id)
    rows = {}
    for page_id, namespace, title, is_redirect in iter_rows(dump_path("page"), REQUIRED_COLUMNS["page"]):
        if page_id in by_id:
            rows[page_id] = (namespace, title, bool(is_redirect))
        if page_id >= last_id:  # page tablosu sayfa numarasına göre sıralı
            break

    def expected(page) -> tuple[int, str, bool]:
        # Dökümde başlık boşluklu ve ad alanı önekli; page tablosunda alt çizgili ve öneksiz
        title = page.title.split(":", 1)[1] if page.namespace != MAIN_NAMESPACE else page.title
        return page.namespace, title.replace(" ", "_"), page.redirect is not None

    mismatches = [page.id for page in sample if rows.get(page.id) != expected(page)]
    redirects = sum(page.redirect is not None for page in sample)
    print(f"  İlk {len(sample)} sayfa ({len(articles)} madde, {redirects} yönlendirme): "
          f"{len(sample) - len(mismatches)} tanesi page tablosuyla tutarlı, {len(mismatches)} farklı"
          + (f" (ör. {mismatches[:5]})" if mismatches else ""))
    return not mismatches


def main() -> None:
    missing = missing_dumps()
    if missing:
        listed = "\n".join(f"  {p}" for p in missing)
        raise SystemExit(f"Eksik döküm dosyaları:\n{listed}\nÖnce: python -m data.download trwiki")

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

    if article_dump_path().exists():
        ok &= inspect_articles()
    else:
        print(f"\nMadde metni dökümü yok: {article_dump_path()}")
        ok = False

    if not ok:
        raise SystemExit("\nDöküm biçimi beklenenden farklı; ayrıştırıcı güncellenmeli.")


if __name__ == "__main__":
    main()
