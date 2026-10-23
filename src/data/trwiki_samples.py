"""3. aşama kapısı için canlı sayfayla elle karşılaştırılacak 20 rastgele madde.

Alt graftan rastgele seçilen her madde için tam graftaki bütün linkleri
(ana ad alanı, yönlendirmeler çözülmüş) bir dosyaya yazılır; alt grafta da
bulunan linkler işaretlenir. Dosyalar compare_live.py ile otomatik olarak da
karşılaştırılabilir: python -m data.compare_live <klasör>
"""
from urllib.parse import quote

import numpy as np

from data.trwiki import DUMP_DATE
from data.trwiki_graph import SUBGRAPH_PATH, TRWIKI_INTERIM, Subgraph, build_full_graph

SAMPLE_DIR = TRWIKI_INTERIM / "samples"
N_SAMPLES = 20
SEED = 2026


def main() -> None:
    full = build_full_graph()
    sub = Subgraph.load(SUBGRAPH_PATH)
    in_subgraph = set(sub.page_ids.tolist())
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    sources = full.edges[:, 0]  # kenarlar kaynağa göre sıralı
    for node in np.random.default_rng(SEED).choice(sub.graph.n_nodes, N_SAMPLES, replace=False).tolist():
        page_id = int(sub.page_ids[node])
        targets = full.edges[np.searchsorted(sources, page_id, "left"):np.searchsorted(sources, page_id, "right"), 1]
        titles = [full.titles[i] for i in np.searchsorted(full.article_ids, targets).tolist()]
        title = sub.titles[node]
        url = f"https://tr.wikipedia.org/wiki/{quote(title)}"
        with (SAMPLE_DIR / f"{page_id}.txt").open("w", encoding="utf-8") as f:
            f.write(f"# {title.replace('_', ' ')}\n# Canlı sayfa: {url}\n")
            f.write(f"# Döküm {DUMP_DATE}: {len(titles)} link (ana ad alanı, yönlendirmeler çözülmüş)\n")
            f.write("# * işaretli linkler alt grafta da var\n")
            for target, target_title in sorted(zip(targets.tolist(), titles, strict=True), key=lambda x: x[1]):
                f.write(f"{'*' if target in in_subgraph else ' '} {target_title.replace('_', ' ')}\n")
        print(f"{title.replace('_', ' ')}: {len(titles)} link, {url}")
    print(f"Yazıldı: {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
