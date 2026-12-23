# Wikirace Agent · Turkish Wikipedia

*[Türkçe](README.tr.md)*

An agent that gets from one Turkish Wikipedia article to a target article by clicking links only (graduation
project in Software Engineering). The project measures, with preregistered experiments, what reinforcement learning
(RL) actually adds to this game.

**Main results**

- **Final test (12,000 tasks, run once):** the PPO-Full v1 agent beat the best supervised ranker, N4, by +0.060 SPL
  [+0.054, +0.067] and +3.4 points of success.
- **What the agent does:** it wins 81% of its games, and in about half of its wins it finds the shortest path or
  one a single click longer. In most losses it gets within two clicks of the target, but the right link never
  enters its options.
- **Second generation:** on the same options, a simple supervised selector matches PPO in SPL. The bottleneck is
  candidate generation and local information, not the decision algorithm.

The project started as an information-cost agent (a game where peeking at a link's intro has a price; stages 1–5)
and evolved into the navigation question. The full story: [project overview](docs/overview.md) · all documents:
[reading guide](docs/README.md). The detailed reports are in Turkish; the overview, the guide and the headline
reports have English versions.

## The app

Play a task yourself, watch an agent decide step by step, or put several agents on one map. The interface is in Turkish;
[how to run it](app/README.md).

**Play:** get from "Işık" (light) to "Buğday" (wheat) by clicking links only.

![Play screen: a Wikipedia-style article with the target, click counter, hint and opponent](docs/images/app-play.png)

**Compare:** the same task played by two agents. Each column is one click closer to the target; the dashed green line is a
shortest route.

![Compare screen: a map with the routes of two agents and a shortest route, and the distance after every click](docs/images/app-compare.png)

Article text in the first picture: Turkish Wikipedia, ["Işık"](https://tr.wikipedia.org/wiki/I%C5%9F%C4%B1k), CC BY-SA 4.0.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Data pipeline, games, rankers, RL agents and the runner of every experiment |
| `src/wikirace/` | [Application API and architecture (Turkish)](docs/architecture/README.md) · N4, B and PPO v1 |
| `tests/` | Unit, integration and experiment tests |
| `docs/` | Stage reports, protocols, preregistrations and decision reports |
| `app/` | Presentation app: play the tasks, watch the agents' games and compare them ([guide](app/README.md)) |

Data and models live locally under `data/` and are not part of the repository.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

To reproduce the experiments with the exact versions they were run with, use [requirements.txt](requirements.txt).

`src` is the source root; modules are imported directly (`from graph import Graph`,
`from data import wikispeedia`).

## Data

```bash
python src/data/download.py wikispeedia
python -m data.extract
python -m data.wikispeedia
```

The Turkish Wikipedia dump (snapshot of 2026-10-01: graph tables about 567 MB, article texts about 1,058 MB) is
downloaded to `data/raw/trwiki/20261001/` and verified against the official SHA-1 digests.

```bash
python src/data/download.py trwiki --date 20261001
python -m data.inspect_trwiki
python -m data.trwiki_feasibility
```

All requests to Wikimedia identify themselves with a User-Agent, run at a low rate and, on a rate limit (429), wait
as long as they are told. The contact information in the User-Agent comes from the `WIKIRACE_CONTACT` environment
variable, as Wikimedia's User-Agent policy requires.

### Turkish subgraph and text features (stage 3)

```bash
python -m data.pageviews
python -m data.trwiki_graph
python -m data.trwiki_texts
.venv/Scripts/python -m pip install -e ".[embeddings]"
python -m data.embeddings
```

- `data.pageviews`: September 2026 page views. Only the tr.wikipedia range (~36 MB) of the 6 GB monthly file is
  downloaded, and it is checked against Wikimedia's list of the 1,000 most-read pages. If the main server is slow:
  `WIKIRACE_OTHER_MIRROR=https://ftp.acc.umu.se/mirror/wikimedia.org/other`.
- `data.trwiki_graph`: the full link graph and the largest strongly connected component of the 30,000 most-read
  articles (29,178 articles).
- `data.trwiki_texts`: intro sections from the article-text dump; title and intro TF-IDF.
- `data.embeddings`: title and intro embeddings with multilingual and BERTurk-based models.

20 random articles to compare with the live pages:

```bash
python -m data.trwiki_samples
python -m data.compare_live data/interim/trwiki/20261001/samples
```

## Evaluation (information-cost game)

```bash
wikirace eval --graph wikispeedia --agents random,title-greedy,intro-greedy,bfs --cost 0.005,0.01,0.02,0.03
```

Agents: `random`, `title-greedy` (never peeks), `intro-greedy` (peeks at all 10 candidates), `threshold` (threshold
rule), `bfs` (lower bound for clicks) and `oracle` (analysis only: makes the always-peeking agent's clicks with at
most one peek per page; not playable in reality). Test sets: `random` (random pairs from the largest strongly
connected component), `stratified` (equal numbers of pairs per shortest-path length), `human` (tasks people played
at least 4 times; only clicks are compared with people). The same seed (`--seed`) gives the same result. All
options: `wikirace eval --help`.

For the Turkish subgraph use `--graph trwiki`; the text representation for title and intro scores is
`--text tfidf`, `--text multilingual` or `--text berturk`. When the title and intro greedy agents run together,
the click difference on games both won and the break-even cost c* of peeking at everything are also printed.

### Distance models (stage 4)

```bash
wikirace train --graph trwiki
wikirace eval --graph trwiki --text models --pairs 2000 --agents random,title-greedy,intro-greedy,threshold,bfs
```

`train` splits the target articles into training, validation and test. It then trains LightGBM distance models
for titles and intros, measures them on the test targets (MAE, recall@10), and tunes the threshold rule's τ for
each c on the validation set. `--text models` plays the agents with these models, on test-target pairs only.

The comparison with West and Leskovec (2012) uses `--rules west-leskovec` (Algorithm 1 of the paper, without a
peek cost). Gate measurements of stages 2–4 (Turkish): [stage 2](docs/1-bilgi-maliyetli/asama2-kapi.md),
[stage 3](docs/1-bilgi-maliyetli/asama3-kapi.md), [stage 4](docs/1-bilgi-maliyetli/asama4-kapi.md).

## Navigation results

The RL components need the `rl` extras:

```bash
.venv/Scripts/python -m pip install -e ".[rl]"
```

Each navigation experiment runs through its own module in `src/`; the commands, hashes and timings are in the
"reproduction" section of the corresponding report. For example (from `src/`):

```bash
python -m nav_ppo_final report      # recomputes the final-test decision from the records
python nav_v1_behaviour.py          # agent-behaviour breakdown (reads existing records only)
```

The protected confirmation and test sets are opened only if their recorded hash matches, and only once; details
in the [final test report](docs/2-navigasyon-v1/navigasyon-ppo-nihai-test.en.md).

## Tests

```bash
pytest
pytest -m "not slow"
ruff check src tests
```

Tests that need data are skipped if the data has not been downloaded.

## Sources and licences

The code is under the [MIT licence](LICENSE). It does not cover the Wikipedia text or the bundled fonts, which keep their
own licences ([fonts](app/src/assets/fonts)).

The article text and infoboxes under `app/public/data` come from the 1 October 2026 dump of
[Turkish Wikipedia](https://tr.wikipedia.org) and were written by its contributors. They are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with images and tables removed and infoboxes rebuilt; the app links every
article to its original. The project is not affiliated with Wikipedia or the Wikimedia Foundation.

[Built with Bilge](https://bilge.gov.tr/license): the agents use scores computed with TÜBİTAK BİLGEM's Bilge-embedding-1B. The
model itself is not part of the repository.

## AI assistance
- Assisted-by: [Claude Code](https://github.com/anthropics/claude-code)
- Assisted-by: [Codex](https://github.com/openai/codex)
