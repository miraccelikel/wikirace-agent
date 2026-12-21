"""Infobox export: parameter splitting, nested template expansion, skipped fields, link rule and shard files."""
import numpy as np

from wikirace.export import infobox as ib
from wikirace.export.io import read_json_gz

NODES = {"Ankara": 1, "Türkiye": 2, "Latife Uşşakî": 3, "Dram": 4}


def resolve(raw: str) -> int:
    return NODES.get(raw.strip(), -1)


CALL = """{{Kişi bilgi kutusu <!-- a comment | with a pipe -->
| ad = [[Örnek Kişi]]
| resim = Örnek.jpg
| resim_boyutu = 220px
| doğumtarihi = {{doğum tarihi ve yaşı|1946|8|19}}
| ölüm_tarihi = {{Ölüm tarihi ve yaşı|1938|11|10|1881|5|19}}
| doğum_yeri = [[Ankara]], {{Bayrakülke|Türkiye}}
| eşi = {{Evlilik|[[Latife Uşşakî|Latife Hanım]]|1923|1925}}
| tür = {{yalın liste|
*[[Dram]]
*Komedi}}
| boy = {{boy|m=1.93}}
| website = {{URL|https://www.example.org/}}
| makam1 = Belediye başkanı
| dönembaşı1 = 1 Ocak 2000
| boş = {{Bilinmeyen şablon|x}}
| imza = İmza.svg
| kaynak = <ref>{{web kaynağı|url=http://a.b}}</ref>
}}"""


def rows_of(rec):
    return {r[0]: r for r in rec["r"] if len(r) > 1}


def test_split_args_keeps_links_and_templates_whole():
    assert ib.split_args("a|[[b|c]]|{{d|e}}|f=g") == ["a", "[[b|c]]", "{{d|e}}", "f=g"]


def test_find_infobox_skips_other_templates():
    lead = "{{Diğer anlamı|x}}\n" + CALL + "\nMetin."
    assert ib.find_infobox(lead) == CALL
    assert ib.find_infobox("{{Kaynaksız}} metin") is None


def test_record_rows_labels_and_expansions():
    rec = ib.infobox_record(CALL, resolve, 0, np.array([1, 3, 4]))
    assert rec["t"] == "Kişi bilgi kutusu" and rec["h"] == "Örnek Kişi"
    rows = rows_of(rec)
    assert rows["Doğum tarihi"][1] == "19 Ağustos 1946"
    assert rows["Ölüm tarihi"][1] == "10 Kasım 1938 (57 yaşında)"
    assert rows["Eşi"][1] == "Latife Hanım (e. 1923–1925)"
    assert rows["Boy"][1] == "1,93 m"
    assert rows["Website"][1] == "example.org"
    tur = rows["Tür"]
    assert tur[1] == "Dram Komedi" and tur[2] == [4]
    # Skipped: images, sizes, signatures, citations; a value whose only content is an unknown template.
    for gone in ("Resim", "Resim boyutu", "İmza", "Kaynak", "Boş"):
        assert gone not in rows
    assert ["Belediye başkanı"] in rec["r"] and "Dönem başı" in rows


def test_value_links_follow_the_graph_edge_rule():
    rows = rows_of(ib.infobox_record(CALL, resolve, 0, np.array([1, 3, 4])))
    text, _, spans = rows["Doğum yeri"][1:]
    assert text == "Ankara, Türkiye"
    assert [text[s:e] for s, e, _ in spans] == ["Ankara", "Türkiye"]
    assert [n for _, _, n in spans] == [1, -1]  # Türkiye resolves but is not an edge of the page
    eşi = rows["Eşi"]
    assert eşi[3] == [[0, 12, 3]]


def test_no_rows_gives_none():
    assert ib.infobox_record("{{Film bilgi kutusu|resim=a.png|boyut=1}}", resolve, 0, np.array([])) is None


def test_label_of():
    assert ib.label_of("doğum_yeri") == "Doğum yeri"
    assert ib.label_of("öncegelen3") == "Önce gelen"
    assert ib.label_of("ilk_yayın") == "İlk yayın"


def test_shards(tmp_path):
    rec = {"t": "X", "h": "", "r": [["A", "b", [], []]]}
    sizes = ib.write_infobox_shards({1: rec}, ib.PAGES_PER_SHARD + 1, tmp_path)
    assert sizes["shards"] == 2
    first = read_json_gz(tmp_path / "infobox" / "b0000.json.gz")
    assert first["first"] == 0 and first["pages"][0] is None and first["pages"][1] == rec
    second = read_json_gz(tmp_path / "infobox" / "b0001.json.gz")
    assert second["first"] == ib.PAGES_PER_SHARD and second["pages"] == [None]
