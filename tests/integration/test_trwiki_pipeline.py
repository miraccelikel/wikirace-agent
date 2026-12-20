"""Phase 3 data pipeline: wikitext cleaning, reading the pageview file from the middle, subgraph selection."""
import bz2

import numpy as np

from data import pageviews, wikitext
from data.trwiki_graph import FullGraph, article_views, select_subgraph

ARTICLE = """{{Kraliyet bilgi kutusu
| isim = Temuçin<br>Cengiz Han
| resim = {{İç şablon|x}}.jpg
}}
<!-- yorum -->
[[Dosya:Cengiz.jpg|küçükresim|[[Taipei]]'deki tasviri]]
'''Cengiz Han''',<ref name="a">Kaynak {{cite|x}}</ref> ([[Moğolca]]: Чингис хаан),<ref name="b" />
[[Moğol İmparatorluğu|Moğol İmparatorluğunun]] kurucusu ve ''ilk'' [[Kağan|kağanıdır]].
Ayrıntılar [https://ornek.org resmî sitede] bulunur&nbsp;[https://bos.org].
{| class="wikitable"
| hücre || [[Tablo linki]]
|}
* Liste öğesi
[[Kategori:Moğol hükümdarları]]

== Hayatı ==
Temuçin 1162'de doğdu.
"""


def test_lead_section_stops_at_first_heading():
    lead = wikitext.lead_section(ARTICLE)
    assert "Hayatı" not in lead and "1162" not in lead
    assert lead.rstrip().endswith("[[Kategori:Moğol hükümdarları]]")


def test_intro_text_is_clean_prose():
    intro = wikitext.intro_text(ARTICLE)
    assert intro == (
        "Cengiz Han, (Moğolca: Чингис хаан), Moğol İmparatorluğunun kurucusu ve ilk kağanıdır. "
        "Ayrıntılar resmî sitede bulunur. Liste öğesi"
    )


def test_template_leftovers_are_cleaned():
    text = "'''Ankara''' ({{dil|tr|Ankara}}) Türkiye'nin başkentidir {{kaynak belirtilmeli}}."
    assert wikitext.to_plain_text(text) == "Ankara Türkiye'nin başkentidir."


def test_intro_falls_back_to_first_section():
    assert wikitext.intro_text("== Giriş ==\n'''X''' bir [[şey]]dir.\n== Sonra ==\nY") == "X bir şeydir."


def test_unclosed_link_is_kept():
    assert wikitext.to_plain_text("Metin [[kapanmayan link") == "Metin [[kapanmayan link"


def bz2_file(n_lines_per_wiki: int) -> tuple[bytes, str]:
    """Fake multi-block pageview file sorted by wiki code."""
    rng = np.random.default_rng(0)
    lines = []
    for wiki in ("aa.wikipedia", "tr.wikibooks", "tr.wikipedia", "tr.wiktionary", "zu.wikipedia"):
        for i in range(n_lines_per_wiki):
            page_id = "null" if i % 50 == 0 else str(i)
            lines.append(f"{wiki} Sayfa_{i:06d} {page_id} desktop {rng.integers(1, 1000)} A1B2")
    text = "\n".join(lines) + "\n"
    return bz2.compress(text.encode(), compresslevel=1), text  # 100 kB blocks: many blocks


def test_decode_from_the_middle_of_a_bz2_file():
    data, text = bz2_file(20_000)
    for offset in (len(data) // 3, len(data) // 2, 2 * len(data) // 3):
        decoded, bit = pageviews.decode_from_middle(data[offset : offset + 200_000])
        assert bit >= 0 and len(decoded) > 10_000
        middle = decoded.split("\n")[1:-1]
        assert "\n".join(middle) in text  # decompressed complete lines are in the same order as in the file


def test_block_offsets_find_every_block():
    data, _ = bz2_file(20_000)
    offsets = pageviews.block_offsets(data)
    assert offsets[0] == 32  # right after the "BZh1" header
    assert len(offsets) > 5


def test_wiki_lines_keep_only_the_wiki():
    _, text = bz2_file(100)
    rows, before, after = pageviews.wiki_lines(text.split("\n")[:-1])
    assert len(rows) == 100 and before == 200 and after == 200
    assert rows[0] == ("Sayfa_000000", "null", "desktop", rows[0][3])


def small_full_graph() -> FullGraph:
    # 10, 20, 30 are connected; 40 only links out; 50 is the main page (Anasayfa)
    edges = [(10, 20), (20, 30), (30, 10), (40, 10), (50, 10), (10, 50)]
    return FullGraph(
        article_ids=np.array([10, 20, 30, 40, 50]),
        titles=["A", "B", "C", "D", "Anasayfa"],
        edges=np.array(edges),
        redirect_from=np.array([99]),
        redirect_to=np.array([20]),
    )


def test_article_views_moves_redirects_and_drops_other_pages():
    views = article_views(small_full_graph(), {10: 5, 99: 7, 20: 1, 12345: 100})
    assert views == {10: 5, 20: 8}


def test_select_subgraph_takes_top_views_then_largest_scc():
    full = small_full_graph()
    sub = select_subgraph(full, {10: 50, 20: 40, 30: 30, 40: 1000, 50: 10_000}, n_top=4)
    # main page excluded; the 4 most viewed: 40, 10, 20, 30; 40 stays outside the component
    assert sub.page_ids.tolist() == [10, 20, 30]
    assert sub.titles == ["A", "B", "C"] and sub.views.tolist() == [50, 40, 30]
    assert sub.graph.n_edges == 3 and sub.graph.has_edge(0, 1) and sub.graph.has_edge(2, 0)


class _FakeEncoder:
    """Stands in for SentenceTransformer: records how it was built and called."""

    built: dict = {}

    def __init__(self, source, device, trust_remote_code, model_kwargs):
        _FakeEncoder.built = {"source": source, "device": device, "trust_remote_code": trust_remote_code,
                              "model_kwargs": model_kwargs}
        self.max_seq_length = 8192

    def encode(self, texts, batch_size, prompt_name, normalize_embeddings, convert_to_numpy, show_progress_bar):
        _FakeEncoder.built.update(batch_size=batch_size, prompt_name=prompt_name, max_seq_length=self.max_seq_length,
                                  normalize=normalize_embeddings)
        return np.ones((len(texts), 3), dtype=np.float64)


def test_embedding_compute_passes_the_model_options(monkeypatch, tmp_path):
    import sys
    import types

    from data import embeddings

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_FakeEncoder))
    model = embeddings.EmbeddingModel(str(tmp_path), prompt_name="sts", trust_remote_code=True, max_seq_length=512,
                                      batch_size=16, gpu_dtype="bfloat16")
    vectors = embeddings.compute(["Ankara", "İzmir"], model, device="cuda")
    assert vectors.shape == (2, 3) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-6)
    assert _FakeEncoder.built == {"source": str(tmp_path), "device": "cuda", "trust_remote_code": True,
                                  "model_kwargs": {"dtype": "bfloat16"}, "batch_size": 16, "prompt_name": "sts",
                                  "max_seq_length": 512, "normalize": True}

    # On the CPU the weights stay float32
    embeddings.compute(["Ankara"], model)
    assert _FakeEncoder.built["device"] == "cpu" and _FakeEncoder.built["model_kwargs"] == {}

    # Without options the model keeps its own token limit and gets no instruction
    embeddings.compute(["Ankara"], embeddings.EmbeddingModel("some/model"))
    assert _FakeEncoder.built["prompt_name"] is None and _FakeEncoder.built["max_seq_length"] == 8192
    assert _FakeEncoder.built["trust_remote_code"] is False


def test_model_with_its_own_code_must_be_downloaded_first(tmp_path):
    import pytest

    from data import embeddings

    with pytest.raises(SystemExit, match="download_bilge"):
        embeddings.compute(["Ankara"], embeddings.EmbeddingModel(str(tmp_path / "yok"), trust_remote_code=True))


def test_bilge_can_be_evaluated_but_stays_out_of_training():
    import datasets
    from data import embeddings

    assert embeddings.MODELS["bilge"].prompt_name == "sts" and embeddings.MODELS["bilge"].trust_remote_code
    assert "bilge" in datasets.EVAL_TEXTS["trwiki"] and "bilge" not in datasets.TEXTS["trwiki"]
    assert set(datasets.TEXTS["trwiki"]) <= set(datasets.EVAL_TEXTS["trwiki"])
