"""Streams MediaWiki SQL dumps (.sql.gz, mysqldump output).

A dump consists of a table definition (CREATE TABLE) followed by long INSERT statements,
each carrying thousands of rows. The file is never loaded into memory as a whole, and the
column order is not assumed either; it is read from the table definition.
"""
import gzip
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np

COLUMN_RE = re.compile(r"^\s+`(\w+)`")
# One row: (...). Quoted strings may contain parentheses, commas and escaped quotes.
ROW_RE = re.compile(r"\(((?:'(?:[^'\\]|\\.)*'|[^'()])*)\)")
# A single value in a row: a quoted string or NULL/a number
VALUE_RE = re.compile(r"'((?:[^'\\]|\\.)*)'|([^,]+)")
ESCAPE_RE = re.compile(r"\\(.)")
ESCAPES = {"0": "\0", "b": "\b", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a"}


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace")


def read_columns(path: Path) -> list[str]:
    """Returns the column names of the CREATE TABLE definition in order."""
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
    """Yields the part of each INSERT statement after VALUES as a single string.

    In older dumps a statement is a single line. In current dumps every row (tuple)
    after VALUES is on its own line and the statement ends on the line ending with ';'.
    Line breaks inside strings are escaped (\\n), so both formats can be read line
    by line.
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
    if not raw:  # quoted string (may be empty)
        return ESCAPE_RE.sub(lambda m: ESCAPES.get(m.group(1), m.group(1)), text) if "\\" in text else text
    if raw == "NULL":
        return None
    try:
        return int(raw)
    except ValueError:
        return float(raw)


def iter_rows(path: Path, columns: list[str] | None = None) -> Iterator[tuple]:
    """Yields each row as a tuple of the requested columns' values.

    Generic reader for tables with text (page, linktarget, redirect). Raises on a row
    whose number of values does not match the table definition, so a parsing error
    never silently produces wrong data.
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
    """Fast reader for tables with integer columns only (pagelinks).

    Turns each INSERT statement into an array of shape (rows x requested columns).
    Reads close to a hundred million rows without a Python loop.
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
