"""4. aşama süreci: hedefe göre bölme, örnek toplama, iki mesafe modelini eğitme,
test hedeflerinde ölçme ve eşik kuralını her c için doğrulama setinde ayarlama.
"""
import math
import time
from dataclasses import asdict

import numpy as np

import datasets
import distance
from agents import ThresholdAgent
from evaluate import run_agent
from features import LEVELS, FeatureBuilder
from pairs import Pairs, random_pairs
from splits import FRACTIONS, split_targets

SIZES = {"train": 4000, "validation": 1000, "test": 2000}  # çift sayısı
TAUS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, math.inf)
# Göz atma maliyetleri. Plan 0,05 / 0,2 / 0,5'i öngörüyordu; 4. aşamanın karar noktasında göz atma
# yalnızca c ≲ 0,03'te kendini amorti ettiği için, takasın var olduğu aralığa çekildi (23 Ekim 2026 kararı,
# docs/asama4-kapi.md). 0,03 eşik kuralının artık göz atmadığı sınırdır.
COSTS = (0.005, 0.01, 0.02, 0.03)
MAX_CLICKS = 100


def split_pairs(graph, splits: dict[str, np.ndarray], sizes: dict[str, int], seed: int) -> dict[str, Pairs]:
    """Her bölüm için hedefi o bölümden seçilen rastgele çiftler."""
    rng = np.random.default_rng(seed)
    nodes = graph.largest_scc()
    return {name: random_pairs(graph, n, rng, nodes, target_nodes=splits[name]) for name, n in sizes.items()}


def tune_thresholds(graph, information, pairs: Pairs, seed: int, costs=COSTS, max_clicks=MAX_CLICKS, log=print):
    """Her c için doğrulama çiftlerinde en düşük cezalı maliyeti veren τ.

    Cezalı maliyet = cezalı tıklama + c × göz atma; kazanılamayan oyun tıklama
    sınırı kadar tıklama sayılır. Ajanın davranışı c'ye değil yalnızca τ'ya
    bağlıdır: her τ bir kez oynanır ve c'den bağımsız iki büyüklük (oyun başına
    cezalı tıklama ve göz atma) saklanır; her c için seçim bunlardan yapılır.
    """
    table = {}
    for tau in TAUS:
        results = run_agent(graph, information, ThresholdAgent(tau), pairs, max_clicks, seed)
        table[f"{tau:g}"] = {
            "success": float(np.mean([r.reached for r in results])),
            "penalized_clicks": float(np.mean([r.clicks if r.reached else max_clicks for r in results])),
            "peeks": float(np.mean([r.peeks for r in results])),
        }
        row = table[f"{tau:g}"]
        log(f"  τ={tau:g}: başarı {row['success']:.1%}, cezalı tıklama {row['penalized_clicks']:.2f}, "
            f"göz atma {row['peeks']:.1f}")
    return choose_thresholds(table, costs), table


def upgrade_table(table: dict[str, dict]) -> dict[str, dict]:
    """Eski biçimdeki tabloyu (c başına cezalı maliyet) c'den bağımsız büyüklüklere çevirir.

    Maliyet c ile doğrusal olduğundan iki c'deki değer yeterlidir:
    göz atma = eğim, cezalı tıklama = c = 0'daki değer.
    """
    upgraded = {}
    for tau, row in table.items():
        if "penalized_clicks" in row:
            upgraded[tau] = row
            continue
        (c1, v1), (c2, v2) = sorted((float(k[5:]), v) for k, v in row.items() if k.startswith("cost_"))[:2]
        peeks = (v2 - v1) / (c2 - c1)
        upgraded[tau] = {"success": row["success"], "penalized_clicks": v1 - c1 * peeks, "peeks": peeks}
    return upgraded


def choose_thresholds(table: dict[str, dict], costs) -> dict[str, float]:
    """Her c için cezalı maliyeti en düşük τ (eşitlikte daha az göz atan, küçük τ)."""

    def cost(row: dict, c: float) -> float:
        return row["penalized_clicks"] + c * row["peeks"]

    taus = sorted(table, key=float)
    return {f"{c:g}": float(min(taus, key=lambda tau, c=c: cost(table[tau], c))) for c in costs}


def train_and_evaluate(graph_name: str, seed: int, sizes: dict[str, int] = SIZES, log=print) -> dict:
    started = time.perf_counter()

    def step(message: str) -> None:
        log(f"[{time.perf_counter() - started:5.0f} sn] {message}")

    graph, articles = datasets.load_graph(graph_name)
    texts = {text: datasets.load_information(graph_name, text, articles) for text in datasets.TEXTS[graph_name]}
    builder = FeatureBuilder(graph, texts)
    splits = split_targets(graph.largest_scc(), seed)
    pairs = split_pairs(graph, splits, sizes, seed)
    step("Hedef bölümleri: " + ", ".join(f"{name} {len(nodes)} hedef / {sizes[name]} çift"
                                        for name, nodes in splits.items()))

    examples = {}
    for name in sizes:
        states = distance.collect_states(graph, texts["tfidf"], pairs[name], seed)
        cap = distance.TRAIN_CANDIDATES if name == "train" else None
        examples[name] = distance.build_examples(builder, graph, states, cap, seed)
        step(f"{name}: {len(states)} durum, {len(examples[name].distance)} aday satırı")

    models = {}
    for level in LEVELS:
        models[level] = distance.train(examples["train"], examples["validation"], level, builder.names(level), seed)
        step(f"{level} modeli: {models[level].best_iteration} ağaç")

    test = examples["test"]
    predictions = {level: models[level].predict(test.features[level]) for level in LEVELS}
    baseline = test.features["title"][:, builder.names("title").index("tfidf_title_sim")]
    metrics = distance.evaluate(test, predictions["title"], predictions["intro"], baseline, seed)
    step("Test hedeflerinde ölçüldü")

    information = distance.ModelInformation(builder, models["title"], models["intro"])
    log("Eşik kuralı, doğrulama çiftlerinde:")
    thresholds, table = tune_thresholds(graph, information, pairs["validation"], seed, log=log)
    step("Eşikler: " + ", ".join(f"c={c}: τ={tau:g}" for c, tau in thresholds.items()))

    importance = {
        level: dict(zip(builder.names(level), models[level].feature_importance("gain").round(1).tolist(), strict=True))
        for level in LEVELS
    }
    meta = {
        "graph": graph_name,
        "texts": list(texts),
        "seed": seed,
        "fractions": list(FRACTIONS),
        "sizes": sizes,
        "features": {level: builder.names(level) for level in LEVELS},
        "rows": {name: int(len(e.distance)) for name, e in examples.items()},
        "trees": {level: models[level].best_iteration for level in LEVELS},
        "metrics": asdict(metrics),
        "importance_gain": importance,
        "costs": list(COSTS),
        "thresholds": thresholds,
        "threshold_table": table,
    }
    distance.save(datasets.model_dir(graph_name), models["title"], models["intro"], meta)
    step(f"Kaydedildi: {datasets.model_dir(graph_name)}")
    return meta


def load_trained(graph_name: str):
    """(graf, düğüm adları, ModelInformation, meta, hedef bölümleri)."""
    graph, articles = datasets.load_graph(graph_name)
    title_model, intro_model, meta = distance.load(datasets.model_dir(graph_name))
    meta["threshold_table"] = upgrade_table(meta["threshold_table"])
    texts = {text: datasets.load_information(graph_name, text, articles) for text in meta["texts"]}
    information = distance.ModelInformation(FeatureBuilder(graph, texts), title_model, intro_model)
    splits = split_targets(graph.largest_scc(), meta["seed"], tuple(meta["fractions"]))
    return graph, articles, information, meta, splits
