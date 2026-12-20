"""Article identity within one frozen graph."""

from unicodedata import normalize


def _key(title: str) -> str:
    text = normalize("NFC", title).replace("_", " ").strip()
    return text.replace("İ", "i").replace("I", "ı").casefold()


class Articles:
    def __init__(self, titles):
        self.titles = tuple(titles)
        self._exact = {title: i for i, title in enumerate(self.titles)}
        if len(self._exact) != len(self.titles):
            raise ValueError("Duplicate article titles")
        self._index = {}
        for title, i in self._exact.items():
            key = _key(title)
            self._index[key] = None if key in self._index else i

    def resolve(self, title: str) -> int:
        if title in self._exact:
            return self._exact[title]
        key = _key(title)
        if key not in self._index:
            raise KeyError(f"Unknown article: {title}")
        node = self._index[key]
        if node is None:
            raise ValueError(f"Ambiguous article, use its exact title: {title}")
        return node
