"""Infobox export: the first infobox call of each game page's lead, as label/value rows parsed from the local dump.

MediaWiki is not run, so the infobox is rebuilt from the raw template call. Labels are the parameter names made
readable (underscores to spaces, a few joined Turkish words split, first letter capitalised), not the template's own
labels. Values are cleaned like the article text (nav_text_index.linearize, imported unchanged): links, line breaks and
plain text are kept, references, tables and files are removed. A small set of frequent nested templates is expanded
to the text it shows (dates, country names, lists, marriage, height, URL); every other nested template is removed
as in the article text. Images, maps, coordinates, sizes and citations are left out. A row whose value ends up empty
is dropped. Value links are clickable only when they are graph edges of the page, the same rule as prose links.

Record: {"t": template, "h": header, "r": [[label, text, breaks, [[start, end, node], ...]] | [heading], ...]}
written to infobox/bNNNN.json.gz in PAGES_PER_SHARD blocks; pages without an infobox are null.
"""
import re
import time
from pathlib import Path

import numpy as np

from wikirace.export.content import PAGES_PER_SHARD
from wikirace.export.io import gz, json_bytes, write_atomic, write_meta

INFOBOX = re.compile(r"bilgi kutusu|infobox|taksokutu|taksonkutu|taxobox", re.IGNORECASE)
COMMENT = re.compile(r"<!--.*?(-->|$)", re.DOTALL)
BR = re.compile(r"<br\s*/?\s*>", re.IGNORECASE)
HEADER_KEYS = ("ad", "adı", "isim", "name", "başlık")
SKIPPED_KEY = re.compile(
    r"resim|görsel|görüntü|image|logo|harita|map|imza|signature|boyut|size|^alt$|_alt$|ikon|icon|embed|pushpin|"
    r"koordinat|coord|^lat|^long|enlem|boylam|altyazı|caption|width|genişlik|renk|colou?r|stil|style|mühür|seal|"
    r"amblem|fotoğraf|^sınıf$|^class$|bayrak|arma|flag|imdb|dipnot|footnote|^ref|kaynak|^format$",
    re.IGNORECASE)
FILE_VALUE = re.compile(r"\.(svg|png|jpe?g|gif|tiff?|webp|ogg|oga|ogv|mp3|wav|webm|pdf)\s*$", re.IGNORECASE)
BARE_URL = re.compile(r"^https?://(?:www\.)?([^/\s]+)\S*$")
PIPE = "\x00"  # {{!}}: a link label written as target{{!}}label; the label is kept
GROUP_HEAD = re.compile(r"^(makam|unvan)\d+$", re.IGNORECASE)
NUMBERED = re.compile(r"^(etiket|label|veri|data|başlık|header)(\d+)$", re.IGNORECASE)
JOINED = {
    "doğumtarihi": "doğum tarihi", "doğumyeri": "doğum yeri", "doğumadı": "doğum adı", "ölümtarihi": "ölüm tarihi",
    "ölümyeri": "ölüm yeri", "etkinyılları": "etkin yılları", "diğeradları": "diğer adları", "dönembaşı": "dönem başı",
    "dönemsonu": "dönem sonu", "öncegelen": "önce gelen", "sonragelen": "sonra gelen", "çıkıştarihi": "çıkış tarihi",
    "özgünad": "özgün ad", "yapımşirketi": "yapım şirketi", "görüntüyönetmeni": "görüntü yönetmeni",
    "dağıtımşirketi": "dağıtım şirketi", "tamadı": "tam adı", "yattığıyer": "yattığı yer", "takmaadı": "takma adı",
    "ölümsebebi": "ölüm sebebi", "bölümsayısı": "bölüm sayısı", "sezonsayısı": "sezon sayısı",
    "yayıntarihi": "yayın tarihi", "kuruluştarihi": "kuruluş tarihi", "resmidil": "resmî dil",
    "başkanyardımcısı": "başkan yardımcısı", "hizmetyılları": "hizmet yılları", "kumandaettiği": "kumanda ettiği",
    "diğerparti": "diğer parti", "sonraegelen": "sonra gelen", "boşisim": "boş isim", "isimveri": "isim veri",
}
MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım",
          "Aralık")
DATE_TEMPLATES = ("doğum tarihi ve yaşı", "doğum tarihi", "ölüm tarihi", "başlangıç tarihi", "açılış tarihi ve yaşı",
                  "film tarihi", "bitiş tarihi")
FLAG_NAME_TEMPLATES = ("bayrakülke", "bayrak", "flagcountry", "flag")
LIST_TEMPLATES = ("yalın liste", "madde işaretsiz liste", "yatay liste", "plainlist", "ubl", "unbulleted list",
                  "hlist", "flatlist")


def split_args(body: str) -> list[str]:
    """Top-level | parts of a template body; [[...]] and {{...}} are not split."""
    parts, depth_b, depth_s, start, i = [], 0, 0, 0, 0
    while i < len(body):
        two = body[i:i + 2]
        if two == "{{":
            depth_b += 1
            i += 2
        elif two == "}}" and depth_b:
            depth_b -= 1
            i += 2
        elif two == "[[":
            depth_s += 1
            i += 2
        elif two == "]]" and depth_s:
            depth_s -= 1
            i += 2
        elif body[i] == "|" and depth_b == 0 and depth_s == 0:
            parts.append(body[start:i])
            start = i = i + 1
        else:
            i += 1
    parts.append(body[start:])
    return parts


def params(call: str) -> tuple[str, list[str], list[tuple[str, str]]]:
    """(template name, positional args, named args in order) of a {{...}} call."""
    from nav_text_index import template_name

    parts = split_args(call[2:-2])
    name = template_name(COMMENT.sub("", parts[0])) or ""
    positional, named = [], []
    for part in parts[1:]:
        key, eq, value = part.partition("=")
        if eq and "[[" not in key and "{{" not in key and key.strip():
            named.append((key.strip(), value.strip()))
        else:
            positional.append(part.strip())
    return name, positional, named


def _int(value: str) -> int | None:
    value = value.strip()
    return int(value) if value.isdigit() else None


def date_text(args: list[str]) -> str | None:
    """'18 Eylül 1953' from year|month|day positional args (year alone, or year and month, also accepted)."""
    nums = [_int(a) for a in args[:3]]
    if not nums or nums[0] is None:
        return None
    y = nums[0]
    m = nums[1] if len(nums) > 1 else None
    d = nums[2] if len(nums) > 2 else None
    if m is None or not 1 <= m <= 12:
        return str(y)
    if d is None or not 1 <= d <= 31:
        return f"{MONTHS[m - 1]} {y}"
    return f"{d} {MONTHS[m - 1]} {y}"


def age_between(a: list[int], b: list[int]) -> int:
    """Whole years from date b (y, m, d) to date a."""
    return a[0] - b[0] - ((a[1], a[2]) < (b[1], b[2]))


def expand(text: str) -> str:
    """Replace the frequent nested templates of a value by the wikitext they show; others are left for linearize."""
    from nav_text_index import brace_spans

    out, at = [], 0
    for start, end in brace_spans(text):
        out.append(text[at:start])
        at = end
        call = text[start:end]
        replaced = expand_call(call)
        out.append(call if replaced is None else replaced)
    out.append(text[at:])
    return "".join(out)


def expand_call(call: str) -> str | None:
    name, pos, named = params(call)
    key = name.lower()
    pos = [expand(p) for p in pos]
    kw = {k.lower(): expand(v) for k, v in named}
    if key == "ölüm tarihi ve yaşı":
        death = date_text(pos[:3])
        nums = [_int(p) for p in pos[:6]]
        if death and len(nums) == 6 and all(n is not None for n in nums):
            return f"{death} ({age_between(nums[:3], nums[3:])} yaşında)"
        return death
    if key == "doğum yılı ve yaşı":
        return pos[0] if pos and _int(pos[0]) is not None else None
    if key in DATE_TEMPLATES:
        return date_text(pos)
    if key in FLAG_NAME_TEMPLATES:
        return f"[[{pos[0]}]]" if pos and pos[0] else None
    if key in LIST_TEMPLATES:
        items = pos
        if len(items) == 1 and "\n" in items[0]:
            items = [line.lstrip("*#: ").strip() for line in items[0].splitlines()]
        return "\n".join(i for i in items if i)
    if key in ("küçük", "small", "nowrap", "nobold", "lang") and pos:
        return pos[-1]
    if key == "evlilik" and pos:
        years = "–".join(p for p in pos[1:3] if p)
        return f"{pos[0]} (e. {years})" if years else pos[0]
    if key == "boy" and "m" in kw:
        return f"{kw['m'].replace('.', ',')} m"
    if key == "url" and pos:
        return re.sub(r"^https?://(www\.)?", "", pos[-1] if len(pos) > 1 else pos[0]).rstrip("/")
    if key == "·":
        return " · "
    if key == "!":
        return PIPE
    return None


def label_of(key: str) -> str:
    from nav_text_index import tr_ucfirst

    text = re.sub(r"^\d+|\d+$", "", key).replace("_", " ").strip()
    text = re.sub(r"\d+(?= )|(?<= )\d+", "", text)
    text = JOINED.get(text.replace(" ", "").lower(), text) if " " not in text else text
    return tr_ucfirst(re.sub(r"\s+", " ", text))


def find_infobox(lead: str) -> str | None:
    """The first top-level template call of the lead whose name marks an infobox."""
    from nav_text_index import brace_spans, template_name

    for start, end in brace_spans(lead):
        call = lead[start:end]
        name = template_name(COMMENT.sub("", split_args(call[2:-2])[0]))
        if name and INFOBOX.search(name):
            return call
    return None


def value_row(raw: str, resolve, node: int, edges: set[int]) -> tuple[str, list[int], list[list[int]]] | None:
    from nav_text_index import linearize

    if FILE_VALUE.search(COMMENT.sub("", raw)):
        return None
    wikitext = BR.sub("\n", expand(raw))
    if PIPE in wikitext:
        wikitext = wikitext.rsplit(PIPE, 1)[1]
    text, breaks, links = linearize(wikitext)
    if not text.strip():
        return None
    bare = BARE_URL.match(text)
    if bare:
        return bare.group(1), [], []
    spans = []
    for link in links:
        if link.kind != "prose" or link.end <= link.start:
            continue
        dst = resolve(link.target)
        ok = dst >= 0 and dst != node and dst in edges
        spans.append([int(link.start), int(link.end), int(dst) if ok else -1])
    spans.sort(key=lambda x: (x[0], x[1]))
    return text, [int(b) for b in breaks], spans


def infobox_record(call: str, resolve, node: int, neighbors: np.ndarray) -> dict | None:
    """The page's infobox record, or None when no row survives."""
    edges = set(int(v) for v in neighbors.tolist())
    name, _, named = params(COMMENT.sub("", call))
    header = ""
    rows: list[list] = []
    labels: dict[str, str] = {}
    for key, raw in named:
        low = key.lower()
        if low in HEADER_KEYS:
            if not header:
                row = value_row(raw, resolve, node, edges)
                header = row[0] if row else ""
            continue
        numbered = NUMBERED.match(low)
        if numbered:
            kind, k = numbered.group(1), numbered.group(2)
            if kind in ("etiket", "label"):
                labels[k] = raw
            elif kind in ("başlık", "header"):
                row = value_row(raw, resolve, node, edges)
                if row:
                    rows.append([row[0]])
            else:
                row = value_row(raw, resolve, node, edges)
                label = value_row(labels.get(k, ""), resolve, node, edges)
                if row and label:
                    rows.append([label[0], *row])
            continue
        if SKIPPED_KEY.search(low) or low.startswith("dosya") or low.endswith("dosyası"):
            continue
        row = value_row(raw, resolve, node, edges)
        if row and GROUP_HEAD.match(low):
            rows.append([row[0]])
        elif row:
            rows.append([label_of(key), *row])
    while rows and len(rows[-1]) == 1:  # a heading with nothing under it
        rows.pop()
    rows = [r for i, r in enumerate(rows) if len(r) > 1 or (i + 1 < len(rows) and len(rows[i + 1]) > 1)]
    if not rows:
        return None
    return {"t": name, "h": header, "r": rows}


def write_infobox_shards(records: dict[int, dict], n_nodes: int, out: Path) -> dict:
    """One file per PAGES_PER_SHARD consecutive nodes, null for a page without an infobox."""
    raw_total = gz_total = 0
    n_shards = (n_nodes + PAGES_PER_SHARD - 1) // PAGES_PER_SHARD
    for k in range(n_shards):
        nodes = range(k * PAGES_PER_SHARD, min((k + 1) * PAGES_PER_SHARD, n_nodes))
        raw = json_bytes({"first": nodes[0], "pages": [records.get(n) for n in nodes]})
        packed = gz(raw)
        write_atomic(out / "infobox" / f"b{k:04d}.json.gz", packed)
        raw_total += len(raw)
        gz_total += len(packed)
    return {"shards": n_shards, "pages_per_shard": PAGES_PER_SHARD, "raw_bytes": raw_total, "gzip_bytes": gz_total}


def export_infobox(out: Path, root: Path) -> dict:
    from data.articles import iter_pages
    from data.trwiki import article_dump_path
    from data.trwiki_graph import SUBGRAPH_PATH, Subgraph
    from data.wikitext import lead_section
    from nav_text_index import MAIN_NS, Resolver
    from wikirace.export.io import source

    started = time.perf_counter()
    sub = Subgraph.load(SUBGRAPH_PATH)
    graph = sub.graph
    resolve = Resolver.from_dump(sub.page_ids)
    node_of = {int(p): i for i, p in enumerate(sub.page_ids.tolist())}
    records: dict[int, dict] = {}
    seen = with_call = 0
    dump = article_dump_path()
    for page in iter_pages(dump):
        if page.namespace != MAIN_NS or page.redirect is not None or page.id not in node_of:
            continue
        seen += 1
        if seen % 5000 == 0:
            print(f"{seen} pages read, {time.perf_counter() - started:.0f} s", flush=True)
        node = node_of[page.id]
        call = find_infobox(lead_section(page.text))
        if call is None:
            continue
        with_call += 1
        rec = infobox_record(call, resolve, node, graph.neighbors(node))
        if rec is not None:
            records[node] = rec
    if seen != graph.n_nodes:
        raise SystemExit(f"{seen} game pages read from the dump, graph has {graph.n_nodes}")
    sizes = write_infobox_shards(records, graph.n_nodes, out)
    record = {**sizes, "pages": seen, "infobox_calls": with_call, "infoboxes": len(records),
              "rows": sum(len(r["r"]) for r in records.values()),
              "rule": "first infobox call of the lead; parameters cleaned like the article text, frequent nested "
                      "templates expanded, images and citations left out",
              "licence": "Türkçe Vikipedi, 1 Ekim 2026 dökümü · CC BY-SA 4.0",
              "sources": {"dump": source(dump, root), "subgraph": source(SUBGRAPH_PATH, root)},
              "seconds": round(time.perf_counter() - started, 1)}
    write_meta(out, "infobox", record)
    return record
