"""Summary results copied unchanged from existing records, each with its source path and hash.

Selection set (3,200 tasks): nav/v2_behaviour/summary.json (the second-generation game-result report).
Final test (12,000 tasks, only the ranker-following agent and the PPO agent were measured):
nav/ppo_final_v1/decision.json (the record behind docs/2-navigasyon-v1/navigasyon-ppo-nihai-test.md) and
nav/v1_behaviour/summary.json. Nothing is recomputed; the final-test tasks are not opened.
"""
import json
from pathlib import Path

from wikirace.export.io import source, write_json_gz, write_meta

SELECTION_AGENTS = {"A": "ranker", "B": "supervised", "B_prime": "extra_label", "C": "tree", "G": "dagger",
                    "D": "ppo"}


def export_results(nav: Path, root: Path, out: Path) -> dict:
    files = {"selection": nav / "v2_behaviour" / "summary.json",
             "final_decision": nav / "ppo_final_v1" / "decision.json",
             "final_behaviour": nav / "v1_behaviour" / "summary.json"}
    data = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in files.items()}
    sel = data["selection"]
    missing = [k for k in SELECTION_AGENTS if k not in sel]
    if missing:
        raise SystemExit(f"selection summary lacks {missing}")
    dec = data["final_decision"]
    doc = {
        "selection": {"set": "selection", "tasks": 3200, "families": SELECTION_AGENTS,
                      "agents": {k: sel[k] for k in SELECTION_AGENTS}},
        "final_test": {"set": "final_test", "tasks": 12000,
                       "policies": {"ranker": dec["policies"]["n4"], "ppo": dec["policies"]["ppo_full_mean"]},
                       "primary": dec["primary"], "ppo_behaviour": data["final_behaviour"]["final_test"]},
        "sources": {k: source(p, root) for k, p in files.items()},
        "documents": {"selection": "docs/3-ikinci-nesil/ikinci-nesil-oyun-sonuclari.md",
                      "final_test": "docs/2-navigasyon-v1/navigasyon-ppo-nihai-test.md"},
    }
    if doc["selection"]["agents"]["A"]["games"] != 3200:
        raise SystemExit("selection summary is not the 3,200-task set")
    write_json_gz(out / "results" / "summary.json.gz", doc)
    record = {"sources": doc["sources"], "documents": doc["documents"]}
    write_meta(out, "results", record)
    return record
