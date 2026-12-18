"""P1 (session 09) read-only checks before the second-generation navigation work.

Verifies the frozen N4 ranker and the three selected PPO-Full checkpoints (hash, training steps, feature names),
recomputes the route audit summary from the saved selection records (no game is replayed), measures local
resources and reads a small, bounded prefix of the local XML dump to estimate the cost of a full streaming pass.
Writes one JSON record under nav/v2_local/09/ and never overwrites it. No protected set is opened.

    python -m nav_v2_checks [--probe-mb 40]
"""
import argparse
import bz2
import contextlib
import ctypes
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from nav_metrics import sha256
from nav_ppo_confirm import N4_MODEL, PPO_MODELS
from nav_sets import nav_root

EXPECTED_STEPS = {0: 200_000, 1: 300_000, 2: 300_000}
N4_FEATURES = ["tfidf_title_sim", "multilingual_title_sim", "berturk_title_sim", "bilge_title_sim",
               "tfidf_page_sim", "multilingual_page_sim", "berturk_page_sim", "bilge_page_sim", "log_degree", "step"]
OUT = ("v2_local", "09")


def checkpoint_steps(path: Path) -> int:
    """num_timesteps stored by Stable-Baselines3 in the checkpoint's 'data' entry (no torch import)."""
    with zipfile.ZipFile(path) as z:
        return int(json.loads(z.read("data"))["num_timesteps"])


def model_features(path: Path) -> list[str]:
    """Feature names from a LightGBM text model header."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("feature_names="):
                return line.strip().split("=", 1)[1].split()
    raise ValueError(f"No feature_names line in {path}")


def identities(nav: Path) -> dict:
    n4 = nav / N4_MODEL[0] / N4_MODEL[1]
    out = {"n4": {"path": str(n4), "sha256": sha256(n4), "features": model_features(n4)}}
    if out["n4"]["sha256"] != N4_MODEL[2] or out["n4"]["features"] != N4_FEATURES:
        raise ValueError("N4 identity mismatch")
    choice = json.loads((nav / "ppo_pilot_v1" / "checkpoint_choice.json").read_text(encoding="utf-8"))
    for seed, (rel, expected) in PPO_MODELS.items():
        path = nav / "ppo_pilot_v1" / "seeds" / rel
        digest, steps = sha256(path), checkpoint_steps(path)
        chosen = choice["seeds"][str(seed)]["chosen"]
        rows = [r["name"] for r in choice["seeds"][str(seed)]["rows"] if r["sha256"] == digest]
        if digest != expected or steps != EXPECTED_STEPS[seed] or rows != [chosen]:
            raise ValueError(f"PPO seed {seed} identity mismatch")
        out[f"ppo_full_seed{seed}"] = {"path": str(path), "sha256": digest, "num_timesteps": steps,
                                       "checkpoint_choice": chosen}
    return out


def memory() -> dict:
    """Total and available physical memory in GiB (Windows API; None elsewhere)."""
    if platform.system() != "Windows":
        return {"total_gib": None, "available_gib": None}

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                    ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                    ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

    s = Status()
    s.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return {"total_gib": round(s.total / 2**30, 2), "available_gib": round(s.available / 2**30, 2)}


def gpu() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                               "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class _Bounded(io.RawIOBase):
    """Raw reader that stops after `limit` bytes and counts what it read."""

    def __init__(self, f, limit: int):
        self.f, self.limit, self.read_bytes = f, limit, 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.f.read(min(len(b), self.limit - self.read_bytes)) if self.read_bytes < self.limit else b""
        self.read_bytes += len(data)
        b[:len(data)] = data
        return len(data)


def dump_probe(path: Path, limit: int, wanted: set[int]) -> dict:
    """Stream at most `limit` compressed bytes; count complete pages, main articles and pages in `wanted`."""
    start = time.perf_counter()
    pages = articles = hits = chars = 0
    with open(path, "rb") as raw:
        bounded = _Bounded(raw, limit)
        try:
            with bz2.open(io.BufferedReader(bounded), "rb") as f:
                events = ET.iterparse(f, events=("start", "end"))
                _, root = next(events)
                ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
                for event, element in events:
                    if event != "end" or element.tag != f"{ns}page":
                        continue
                    pages += 1
                    if element.findtext(f"{ns}ns") == "0" and element.find(f"{ns}redirect") is None:
                        articles += 1
                        if int(element.findtext(f"{ns}id")) in wanted:
                            hits += 1
                            chars += len(element.findtext(f"{ns}revision/{ns}text") or "")
                    root.clear()
        except (EOFError, ET.ParseError):
            pass  # the bounded prefix ends inside a page
        read = bounded.read_bytes
    seconds = time.perf_counter() - start
    size = path.stat().st_size
    return {"compressed_bytes_read": read, "file_bytes": size, "seconds": round(seconds, 2), "pages": pages,
            "main_articles": articles, "wanted_pages": hits, "wanted_mean_chars": round(chars / hits) if hits else None,
            "full_stream_minutes_estimate": round(size / read * seconds / 60, 1) if read else None}


def route_summary() -> dict:
    """The route audit report recomputed from saved selection records only."""
    import nav_route_report

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        nav_route_report.report()
    return json.loads(buffer.getvalue())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe-mb", type=int, default=40, choices=range(1, 101), metavar="1-100")
    args = parser.parse_args(argv)
    nav = nav_root()
    out_dir = nav.joinpath(*OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "checks.json"
    if out.exists():
        raise FileExistsError(out)

    from data.trwiki import article_dump_path
    from data.trwiki_graph import SUBGRAPH_PATH, Subgraph

    started = time.perf_counter()
    record = {"identities": identities(nav)}
    route = route_summary()
    (out_dir / "route_report.json").write_text(json.dumps(route, ensure_ascii=False), encoding="utf-8")
    record["route_report_sha256"] = sha256(out_dir / "route_report.json")
    dump = article_dump_path()
    record["dump"] = {"path": str(dump), "sha256": sha256(dump),
                      "probe": dump_probe(dump, args.probe_mb * 2**20,
                                          set(Subgraph.load(SUBGRAPH_PATH).page_ids.tolist()))}
    import lightgbm
    import numpy

    record["resources"] = {"cpu": platform.processor(), "logical_cpus": os.cpu_count(), **memory(), "gpu": gpu(),
                           "disk_free_gib": round(shutil.disk_usage(nav).free / 2**30, 1)}
    record["versions"] = {"python": sys.version.split()[0], "numpy": numpy.__version__,
                          "lightgbm": lightgbm.__version__}
    record["code_sha256"] = {name: sha256(Path(__file__).with_name(name))
                             for name in ("nav_v2_checks.py", "nav_route_report.py", "nav_route_audit.py")}
    record["command"] = sys.argv
    record["seconds"] = round(time.perf_counter() - started, 1)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
