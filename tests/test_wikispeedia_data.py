"""İndirilmiş Wikispeedia metinleri ve insan yollarıyla doğrulamalar; veri yoksa (ör. CI'de) atlanır.

Graf ve BFS doğrulamaları test_graph_wikispeedia.py'dedir.
"""
import pytest

from data import wikispeedia

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not wikispeedia.GRAPH_DIR.exists(), reason="Wikispeedia verisi indirilmemiş"),
]


@pytest.fixture(scope="module")
def articles():
    return wikispeedia.load_graph()[0]


def test_human_paths():
    paths = wikispeedia.load_human_paths()
    assert len(paths) == 51_318
    assert sum("<" in path for path in paths) > 0


def test_display_titles(articles):
    titles = {wikispeedia.display_title(a) for a in articles}
    assert {"Åland", "Wolfgang Amadeus Mozart", "Zebra"} <= titles


def test_every_article_has_an_intro(articles):
    empty = [a for a in articles if not wikispeedia.extract_intro(wikispeedia.read_text(a))]
    assert empty == []


@pytest.mark.parametrize(
    ("article", "starts_with", "excludes"),
    [
        # Resim altları ("The Bay of Fundy at high tide") girişe girmez; ikinci paragraf girer
        ("Tide", "The tide is the cyclic rising", "Bay of Fundy at high"),
        # Bilgi kutusu satırları ("Kingdom: Animalia") girişe girmez
        ("Zebra", "The Zebra is a part of the horse family", "Kingdom"),
        # Girintisiz bilgi kutusu satırları bölüm başlığı sanılmaz
        ("David_Attenborough", "Sir David Frederick Attenborough", "Notable Prizes"),
        # Paragrafa boş satırsız yapışık tablo girişe girmez
        ("Carboniferous", "The Carboniferous is a major division", "Tournaisian"),
    ],
)
def test_intro_extraction(article, starts_with, excludes):
    intro = wikispeedia.extract_intro(wikispeedia.read_text(article))
    assert intro.startswith(starts_with)
    assert excludes not in intro


def test_intro_stops_at_first_section():
    intro = wikispeedia.extract_intro(wikispeedia.read_text("Tide"))
    assert "Tidal terminology" not in intro and "high high" not in intro
    assert "the gradient of the Sun's field" in intro  # girişin ikinci paragrafı
