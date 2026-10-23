"""Vikipedi madde metni dökümünü (pages-articles.xml.bz2) akış halinde okur.

Döküm yaklaşık 1 GB sıkıştırılmış XML'dir ve belleğe alınmaz: her <page> öğesi
okunup verildikten sonra ağaçtan silinir. Giriş bölümünün vikimetinden
çıkarılması 3. aşamanın işidir; burada yalnızca sayfalar ve ham metinleri okunur.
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
    title: str  # boşluklu ve ad alanı önekli: "Cengiz Han", "Vikipedi:Hakkında"
    redirect: str | None  # yönlendirme sayfasıysa hedef başlık
    text: str  # son sürümün vikimetni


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
            root.clear()  # okunan sayfaları bellekten at
