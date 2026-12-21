"""Deterministic writers and the data manifest."""

import gzip
import hashlib
import json
import os
from pathlib import Path

FORMAT_VERSION = 1


def json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")


def gz(data: bytes) -> bytes:
    """gzip with a fixed header (no time stamp, no file name), so equal input gives equal bytes."""
    return gzip.compress(data, compresslevel=9, mtime=0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json_gz(path: Path, obj) -> int:
    """Writes gzipped JSON; returns the uncompressed size."""
    raw = json_bytes(obj)
    write_atomic(path, gz(raw))
    return len(raw)


def read_json_gz(path: Path):
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def write_meta(out: Path, stage: str, record: dict) -> None:
    """Sources and counts of one stage; merged into the manifest."""
    write_atomic(out / "meta" / f"{stage}.json", json_bytes(record))


def source(path: Path, root: Path) -> dict:
    """A source file as repo-relative path and SHA-256."""
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    return {"path": rel, "sha256": sha256_file(path)}


def build_manifest(out: Path) -> dict:
    files = {}
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        rel = path.relative_to(out).as_posix()
        if rel == "manifest.json" or rel.endswith(".tmp"):
            continue
        files[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    stages = {}
    for path in sorted((out / "meta").glob("*.json")):
        stages[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    total = sum(f["bytes"] for f in files.values())
    manifest = {"format": FORMAT_VERSION, "files": files, "stages": stages, "total_bytes": total}
    write_atomic(out / "manifest.json", json_bytes(manifest))
    return manifest
