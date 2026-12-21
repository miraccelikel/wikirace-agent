"""Read the local graph and frozen scoring resources without loading any splits."""

import hashlib
from pathlib import Path


def verify_file(root: Path, entry: dict) -> Path:
    path = root / entry["path"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def load_engine(verify):
    import lightgbm as lgb

    import datasets
    import distance
    from nav_rankers import REPRESENTATIONS, RankerInformation, load_texts
    from wikirace.core import Articles
    from wikirace.features import build_features
    from wikirace.navigation import Engine

    for name in ("graph", "meta", "title", "intro"):
        verify(name)
    graph, titles = datasets.load_graph("trwiki")
    title, intro, meta = distance.load(datasets.model_dir("trwiki"))
    texts = load_texts(REPRESENTATIONS["C"], titles)
    phase4 = distance.ModelInformation(build_features(graph, texts, meta["texts"]), title, intro)
    model = lgb.Booster(model_file=str(verify("n4")))
    ranking = RankerInformation(build_features(graph, texts, REPRESENTATIONS["C"]), model, "lambdarank")
    return Engine(Articles(titles), graph, ranking, texts["bilge"], phase4)
