"""Streams the Wikipedia article text dump (pages-articles.xml.bz2).

The dump is about 1 GB of compressed XML and is never loaded into memory: each <page>
element is removed from the tree after it has been read and yielded. Extracting the
lead section from the wikitext is Phase 3's job; this module only reads pages and their raw text.
"""
import bz2
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Page:
    id: int
    namespace: int
    title: str  # with spaces and namespace prefix: "Cengiz Han", "Vikipedi:Hakkında"
    redirect: str | None  # target title if this is a redirect page
    text: str  # wikitext of the latest revision


def iter_pages(path: Path) -> Iterator[Page]:
    with bz2.open(path, "rb") as f:
        events = ET.iterparse(f, events=("start", "end"))
        _, root = next(events)  # <mediawiki>
        ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
        for event, element in events:
            if event != "end" or element.tag != f"{ns}page":
                continue
            redirect = element.find(f"{ns}redirect")
            yield Page(
                id=int(element.findtext(f"{ns}id")),
                namespace=int(element.findtext(f"{ns}ns")),
                title=element.findtext(f"{ns}title"),
                redirect=redirect.get("title") if redirect is not None else None,
                text=element.findtext(f"{ns}revision/{ns}text") or "",
            )
            root.clear()  # drop pages already read from memory
