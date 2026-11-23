"""Checks on the downloaded Wikispeedia texts and human paths; skipped without the data (e.g. in CI).

Graph and BFS checks are in test_graph_wikispeedia.py.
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
        # Image captions ("The Bay of Fundy at high tide") do not enter the intro; the second paragraph does
        ("Tide", "The tide is the cyclic rising", "Bay of Fundy at high"),
        # Infobox lines ("Kingdom: Animalia") do not enter the intro
        ("Zebra", "The Zebra is a part of the horse family", "Kingdom"),
        # Unindented infobox lines are not mistaken for section headings
        ("David_Attenborough", "Sir David Frederick Attenborough", "Notable Prizes"),
        # A table stuck to a paragraph without a blank line does not enter the intro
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
    assert "the gradient of the Sun's field" in intro  # second paragraph of the intro
