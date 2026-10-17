"""MediaWiki SQL dökümlerini (.sql.gz, mysqldump çıktısı) akış halinde okur.

Bir döküm, tablo tanımı (CREATE TABLE) ve ardından her biri binlerce satır
taşıyan uzun INSERT komutlarından oluşur. Dosya belleğe bütün olarak alınmaz;
sütun sırası da sabit varsayılmaz, tablo tanımından okunur.
"""
import gzip
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np

COLUMN_RE = re.compile(r"^\s+`(\w+)`")
# Bir satır: (...). Tırnaklı metinler parantez, virgül ve kaçışlı tırnak içerebilir.
ROW_RE = re.compile(r"\(((?:'(?:[^'\\]|\\.)*'|[^'()])*)\)")
# Satırdaki tek bir değer: tırnaklı metin ya da NULL/sayı
VALUE_RE = re.compile(r"'((?:[^'\\]|\\.)*)'|([^,]+)")
ESCAPE_RE = re.compile(r"\\(.)")
ESCAPES = {"0": "\0", "b": "\b", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a"}


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace")


def read_columns(path: Path) -> list[str]:
    """CREATE TABLE tanımındaki sütun adlarını sırasıyla döndürür."""
    with _open(path) as f:
        for line in f:
            if line.startswith("CREATE TABLE"):
                break
        else:
            raise ValueError(f"Tablo tanımı bulunamadı: {path}")
        columns = []
        for line in f:
            if line.startswith(")"):
                return columns
            m = COLUMN_RE.match(line)
            if m:
                columns.append(m.group(1))
    raise ValueError(f"Tablo tanımı yarım kalmış: {path}")


def _column_indices(path: Path, columns: list[str] | None) -> tuple[list[str], list[int]]:
    all_columns = read_columns(path)
    if columns is None:
        return all_columns, list(range(len(all_columns)))
    missing = [c for c in columns if c not in all_columns]
    if missing:
        raise ValueError(f"{path.name} içinde beklenen sütunlar yok: {missing}")
    return all_columns, [all_columns.index(c) for c in columns]


def _insert_values(path: Path) -> Iterator[str]:
    """Her INSERT komutunun VALUES sonrasındaki kısmını tek bir metin olarak verir.

    Eski dökümlerde bir komut tek satırdır. Güncel dökümlerde VALUES'tan sonra
    her satır (tuple) ayrı bir satırdadır ve komut ';' ile biten satırda biter.
    Metinlerdeki satır sonları kaçışlı (\\n) yazıldığı için iki biçim de
    satır satır okunabilir.
    """
    with _open(path) as f:
        parts = None
        for line in f:
            if parts is None:
                if not line.startswith("INSERT INTO"):
                    continue
                line = line[line.index(" VALUES") + 7:]
                parts = []
            line = line.strip()
            parts.append(line)
            if line.endswith(";"):
                yield "".join(parts).rstrip(";")
                parts = None


def _convert(text: str, raw: str):
    if not raw:  # tırnaklı metin (boş metin de olabilir)
        return ESCAPE_RE.sub(lambda m: ESCAPES.get(m.group(1), m.group(1)), text) if "\\" in text else text
    if raw == "NULL":
        return None
    try:
        return int(raw)
    except ValueError:
        return float(raw)


def iter_rows(path: Path, columns: list[str] | None = None) -> Iterator[tuple]:
    """Her satırı, istenen sütunların değerlerinden oluşan bir demet olarak verir.

    Metin içeren tablolar (page, linktarget, redirect) için genel okuyucu.
    Değer sayısı tablo tanımıyla uyuşmayan satırda hata verir; böylece
    ayrıştırma hatası sessizce yanlış veri üretmez.
    """
    all_columns, indices = _column_indices(path, columns)
    n_columns = len(all_columns)
    for values in _insert_values(path):
        for m in ROW_RE.finditer(values):
            fields = VALUE_RE.findall(m.group(1))
            if len(fields) != n_columns:
                raise ValueError(
                    f"{path.name}: {n_columns} sütun beklenirken {len(fields)} değer okundu: "
                    f"{m.group(0)[:200]}"
                )
            yield tuple(_convert(*fields[i]) for i in indices)


def iter_int_chunks(path: Path, columns: list[str]) -> Iterator[np.ndarray]:
    """Yalnızca tamsayı sütunlu tablolar (pagelinks) için hızlı okuyucu.

    Her INSERT komutunu (satır sayısı x istenen sütun sayısı) boyutlu bir
    diziye çevirir. Yüz milyona yakın satırı Python döngüsü olmadan okur.
    """
    all_columns, indices = _column_indices(path, columns)
    n_columns = len(all_columns)
    for values in _insert_values(path):
        n_rows = values.count("(")
        flat = np.fromstring(values.replace("(", "").replace(")", ""), dtype=np.int64, sep=",")
        if flat.size != n_rows * n_columns:
            raise ValueError(
                f"{path.name}: {n_rows} satır x {n_columns} sütun beklenirken "
                f"{flat.size} tamsayı okundu (tamsayı olmayan değer olabilir)"
            )
        yield flat.reshape(n_rows, n_columns)[:, indices]
