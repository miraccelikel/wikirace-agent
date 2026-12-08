"""wikirace command line: output encoding and end-to-end runs on a small synthetic graph."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

import cli
import datasets
from conftest import random_graph
from information import TfidfInformation
from tfidf import TfidfModel

SRC = Path(__file__).resolve().parents[1] / "src"


def test_help_survives_a_legacy_code_page():
    # Redirected output falls back to the legacy code page on Windows; τ and ρ are not in cp1254
    env = {**os.environ, "PYTHONIOENCODING": "cp1254", "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-c", "import cli; cli.main(['eval', '--help'])"],
                          capture_output=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "τ" in done.stdout.decode("utf-8")


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    """Replaces the Wikispeedia graph and text representation with a small homophilous graph."""
    graph = random_graph(150, 900, seed=11)
    names = [f"Madde_{u}" for u in range(graph.n_nodes)]
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    information = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    monkeypatch.setattr(datasets, "load_graph", lambda name: (graph, names))
    monkeypatch.setattr(datasets, "load_information", lambda name, text, articles: information)
    monkeypatch.setattr(datasets, "model_dir", lambda name: tmp_path / "models")
    return graph


def test_eval_prints_tables_and_writes_csv(synthetic, tmp_path, capsys):
    out = tmp_path / "games.csv"
    cli.main(["eval", "--pairs", "40", "--agents", "random,title-greedy,intro-greedy,threshold,bfs",
              "--csv", str(out)])
    printed = capsys.readouterr().out
    assert "40 çift" in printed and "Cezalı maliyet" in printed and "Göz atmanın değeri" in printed
    for name in ("random", "title-greedy", "intro-greedy", "threshold τ=0.05", "bfs"):
        assert name in printed
    with out.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][:3] == ["agent", "start", "target"] and len(rows) == 1 + 5 * 40


@pytest.mark.slow
def test_train_then_eval_with_models(synthetic, tmp_path, capsys):
    cli.main(["train", "--graph", "wikispeedia", "--train-pairs", "60", "--validation-pairs", "20",
              "--test-pairs", "20"])
    assert (tmp_path / "models" / "meta.json").exists()
    assert "recall@10" in capsys.readouterr().out

    cli.main(["eval", "--text", "models", "--pairs", "20", "--agents", "title-greedy,intro-greedy,threshold"])
    printed = capsys.readouterr().out
    assert "test hedefleri" in printed
    # The threshold rule plays once per c with the τ chosen on the validation games
    for c in ("0.005", "0.01", "0.02", "0.03"):
        assert f"threshold c={c}" in printed

    # Short-path games: the threshold rule is tuned again on validation games with the same limit
    cli.main(["eval", "--text", "models", "--pairs", "20", "--agents", "title-greedy,threshold", "--max-distance", "2"])
    printed = capsys.readouterr().out
    assert "en kısa yol ≤ 2" in printed and "doğrulama oyunlarında" in printed
    assert "ℓ*=3" not in printed
