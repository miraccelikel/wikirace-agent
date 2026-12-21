import pytest

from wikirace.core import Articles


def test_title_resolution():
    articles = Articles(["İzmir", "Iğdır", "Van_Gölü", "ABC", "Abc"])
    assert [articles.resolve(t) for t in ("izmir", "ığdır", "Van Gölü", "ABC", "Abc")] == list(range(5))
    with pytest.raises(ValueError, match="Ambiguous"):
        articles.resolve("abc")
    with pytest.raises(KeyError):
        articles.resolve("Unknown")
    with pytest.raises(ValueError, match="Duplicate"):
        Articles(["A", "A"])
