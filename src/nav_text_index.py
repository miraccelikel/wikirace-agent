"""Local text and link index of the 29,178 game articles (P2, session 10). Diagnostics and R1 inputs only.

One streaming pass over the local pages-articles XML dump stores, for every game article, its sections, the
sentences that carry a link, and every [[link]] occurrence with its resolved target node, the kind of place it
appears in, its section, sentence, relative position and order. Template pages (namespace 10) are read in the same
pass so that graph links coming from template expansion can be traced to a template's own source text.

Link kinds:
  prose    visible running text (paragraphs, lists) after the same cleaning as data.wikitext.to_plain_text
  template inside a template call in the article's raw text (infobox parameters, footnote templates, ...)
  table    inside a {| ... |} table
  ref      inside <ref> ... </ref>
  caption  inside the caption of a file link
  template_arg  a plain template parameter value that names a game article ({{Bayraksimge|Brezilya}});
           not link syntax, kept only as unverified evidence for template-generated links

Graph edges u -> v come from the pagelinks table, so links produced by template expansion may not appear in u's raw
wikitext at all. Such an edge is classified as "template_source" only when a template that u transcludes (directly
or through nested templates, up to TEMPLATE_DEPTH) contains [[v]] in its own source; otherwise "unresolved". An
unresolved edge is never counted as a template link.

The index holds only what an article's own text shows (u -> v). It stores no task, no target label, no distance and
no reverse (in-link) list. The main graph and the v1 texts are not modified. Output: nav/v2_local/10/.

    python -m nav_text_index sample [--pages 40]   # mapping check on a small sample of training articles
    python -m nav_text_index run                   # full pass; resumes from completed chunks
    python -m nav_text_index report                # coverage of unique directed graph edges
"""
import argparse
import bisect
import hashlib
import html
import json
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from data.wikitext import (
    COMMENT,
    DROPPED_LINK_PREFIXES,
    EXTERNAL_LINK,
    HEADING,
    HTML_TAG,
    LIST_MARKER,
    MAGIC_WORD,
    REF,
    REF_EMPTY,
    TABLE,
    WHITESPACE,
    _remove_templates,
    lead_section,
    to_plain_text,
)
from data.wikitext import _replace_links as plain_links

KINDS = ("prose", "template", "table", "ref", "caption", "template_arg")
LINK_KINDS = KINDS[:5]  # template_arg is a plain parameter value, not [[link]] syntax
KIND = {k: i for i, k in enumerate(KINDS)}
TEMPLATE_NS, MAIN_NS = 10, 0
TEMPLATE_PREFIXES = ("şablon", "template")
TEMPLATE_DEPTH = 3
CHUNK_PAGES, CHUNK_TEMPLATES = 1000, 20000
OUT = ("v2_local", "10")
# Sentinels: \x01<index>\x02 label \x03 marks a prose link; \x04 marks a line break (paragraph or list item)
OPEN, MID, CLOSE, BREAK = "\x01", "\x02", "\x03", "\x04"
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÇĞİÖŞÜÂÎÛ0-9\"“'(\[])")
TEMPLATE_CALL = re.compile(r"\{\{\s*([^{}|\n]+?)\s*(?=\||\}\})")
NOINCLUDE = re.compile(r"<noinclude>.*?(?:</noinclude>|$)", re.IGNORECASE | re.DOTALL)
ONLYINCLUDE = re.compile(r"<onlyinclude>(.*?)(?:</onlyinclude>|$)", re.IGNORECASE | re.DOTALL)
INCLUDEONLY_TAG = re.compile(r"</?includeonly>", re.IGNORECASE)
# Extension tags whose content is not parsed as wikitext: [[...]] inside them is not a page link. Their text is
# kept exactly as data.wikitext.to_plain_text keeps it; only the link records are left out.
NON_WIKITEXT = re.compile(r"<(timeline|nowiki|pre|math|chem|ce|syntaxhighlight|source|score|graph|mapframe|"
                          r"maplink|templatedata)\b[^>]*?(?<!/)>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
MAX_ARG_CHARS = 80
SENTINEL = re.compile(r"\x01\d+\x02|\x03")
# data.wikitext.QUOTES (two or more apostrophes) where prose-link sentinels may sit inside the run
# data.wikitext.EMPTY_PARENS, SPACE_BEFORE_PUNCTUATION and SPACE_AFTER_PAREN with line-break markers counted as
# whitespace and link sentinels allowed between the space and the punctuation (labels such as [[.40 S&W]])
_WS = r"[\s\x04]"
EMPTY_PARENS_S = re.compile(rf"\({_WS}*[,;]?{_WS}*\)")
SPACE_BEFORE_PUNCTUATION_S = re.compile(rf"{_WS}*\s{_WS}*((?:\x01\d+\x02|\x03)*[.,;:!?)])")
SPACE_AFTER_PAREN_S = re.compile(rf"\({_WS}*\s{_WS}*")
QUOTE_RUN = re.compile(r"'(?:(?:\x01\d+\x02|\x03)*')+")


# ---------------------------------------------------------------- titles

def tr_ucfirst(text: str) -> str:
    """MediaWiki first-letter capitalisation for Turkish: i -> İ, ı -> I."""
    if not text:
        return text
    head = {"i": "İ", "ı": "I"}.get(text[0], text[0].upper())
    return head + text[1:]


def normalize_title(raw: str) -> str:
    """Link target -> page title with spaces: entities decoded, anchor and leading colon dropped, first letter up."""
    title = html.unescape(raw).replace("_", " ")
    title = title.split("#", 1)[0]
    title = WHITESPACE.sub(" ", title).strip()
    if title.startswith(":"):
        title = title[1:].strip()
    return tr_ucfirst(title)


def template_name(raw: str) -> str | None:
    """Transclusion name -> template title without prefix; None for parser functions, magic words, other spaces."""
    name = html.unescape(raw).replace("_", " ").strip()
    if not name or name.startswith(("#", ":")) or "{" in name or "}" in name:
        return None
    prefix, colon, rest = name.partition(":")
    if colon:
        if prefix.strip().lower() in TEMPLATE_PREFIXES:
            name = rest
        else:
            return None  # subst:, DEFAULTSORT:, other namespaces
    name = WHITESPACE.sub(" ", name).strip()
    return tr_ucfirst(name) if name else None


def transclusions(text: str) -> list[str]:
    """Names of all templates called in the text, nested calls included, in order of first appearance."""
    names, seen = [], set()
    for match in TEMPLATE_CALL.finditer(text):
        name = template_name(match.group(1))
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


# ---------------------------------------------------------------- spans

def link_spans(text: str) -> Iterator[tuple[int, int]]:
    """(start, end) of top-level [[...]] links, nesting respected; an unclosed link stops the scan."""
    i = 0
    while True:
        start = text.find("[[", i)
        if start == -1:
            return
        depth, j = 0, start
        while j < len(text) - 1:
            if text.startswith("[[", j):
                depth += 1
                j += 2
            elif text.startswith("]]", j):
                depth -= 1
                j += 2
                if depth == 0:
                    break
            else:
                j += 1
        else:
            return
        yield start, j
        i = j


def all_links(text: str) -> list[str]:
    """Targets of every [[...]] in the text, nested ones (file captions, labels) included."""
    out = []
    for start, end in link_spans(text):
        inner = text[start + 2:end - 2]
        out.append(inner.split("|", 1)[0])
        if "|" in inner:
            out.extend(all_links(inner.split("|", 1)[1]))
    return out


def brace_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of top-level {{...}} template calls, nesting respected."""
    spans, depth, start, i = [], 0, 0, 0
    while i < len(text) - 1:
        pair = text[i:i + 2]
        if pair == "{{":
            if depth == 0:
                start = i
            depth += 1
            i += 2
        elif pair == "}}" and depth:
            depth -= 1
            i += 2
            if depth == 0:
                spans.append((start, i))
        else:
            i += 1
    return spans


def template_args(text: str) -> list[tuple[str, str | None]]:
    """(value, template) for every plain parameter value of every template call, nested calls included.

    Nested calls and links are masked first; values with a line break, longer than MAX_ARG_CHARS or made of digits
    only are skipped. Values are candidate titles only; whether the template turns them into links is not known.
    """
    out = []
    for start, end in brace_spans(text):
        inner = text[start + 2:end - 2]
        if inner.startswith("{"):
            continue  # {{{parameter}}}
        masked = list(inner)
        for a, b in [*brace_spans(inner), *link_spans(inner)]:
            masked[a:b] = " " * (b - a)
        parts = "".join(masked).split("|")
        name = template_name(parts[0])
        for part in parts[1:]:
            value = part.split("=", 1)[1] if "=" in part else part
            value = value.strip()
            if value and "\n" not in value and len(value) <= MAX_ARG_CHARS and not value.isdigit():
                out.append((value, name))
        out.extend(template_args(inner))
    return out


def _is_dropped(target: str) -> bool:
    prefix, colon, _ = target.strip().partition(":")
    return bool(colon) and prefix.strip().lower() in DROPPED_LINK_PREFIXES


# ---------------------------------------------------------------- linearisation

@dataclass
class Link:
    target: str  # raw link target
    kind: str
    start: int = -1  # character span in the section's plain text (prose links only)
    end: int = -1
    template: str | None = None


@dataclass
class Section:
    level: int  # 0 for the lead
    title: str
    text: str  # plain text, same cleaning as to_plain_text
    breaks: list[int] = field(default_factory=list)  # line-break positions in text
    links: list[Link] = field(default_factory=list)


def _replace_links(text: str, links: list[Link]) -> str:
    """Like data.wikitext._replace_links, but wraps each article link's display text in sentinels."""
    out, i = [], 0
    verbatim = [(m.start(), m.end()) for m in NON_WIKITEXT.finditer(text)]
    for start, end in link_spans(text):
        out.append(text[i:start])
        i = end
        if any(a <= start < b for a, b in verbatim):
            out.append(plain_links(text[start:end]))  # v1 text, no link record
            continue
        inner = text[start + 2:end - 2]
        target = inner.split("|", 1)[0]
        if _is_dropped(target):
            if "|" in inner:  # captions of file links are not prose in v1; keep their links apart
                links.extend(Link(t, "caption") for t in all_links(inner.split("|", 1)[1]))
        else:
            label = inner.rsplit("|", 1)[1] if "|" in inner else target.strip()
            k = len(links)
            links.append(Link(target, "prose"))
            out.append(f"{OPEN}{k}{MID}{plain_links(label)}{CLOSE}")
    out.append(text[i:])
    return "".join(out)


def linearize(wikitext: str) -> tuple[str, list[int], list[Link]]:
    """Plain text of a section, its line-break positions and its links (prose spans in plain-text coordinates).

    The cleaning steps and their order are those of data.wikitext.to_plain_text; removed regions (references,
    templates, tables) give their links a kind instead of being lost.
    """
    links: list[Link] = []
    text = COMMENT.sub("", wikitext)
    text = REF_EMPTY.sub("", text)
    for match in REF.finditer(text):
        links.extend(Link(t, "ref") for t in all_links(match.group(0)))
    text = REF.sub("", text)
    for start, end in brace_spans(text):
        call = text[start:end]
        names = transclusions(call)
        links.extend(Link(t, "template", template=names[0] if names else None) for t in all_links(call))
        links.extend(Link(value, "template_arg", template=name) for value, name in template_args(call))
    text = _remove_templates(text)
    for match in TABLE.finditer(text):
        links.extend(Link(t, "table") for t in all_links(match.group(0)))
    text = TABLE.sub("", text)
    text = _replace_links(text, links)
    text = EXTERNAL_LINK.sub(lambda m: m.group(1) or "", text)
    text = HTML_TAG.sub("", text)
    text = MAGIC_WORD.sub("", text)
    text = QUOTE_RUN.sub(lambda m: "".join(SENTINEL.findall(m.group(0))), text)  # QUOTES, across sentinels
    text = LIST_MARKER.sub("", text)
    text = text.replace("\n", BREAK + " ")
    text = html.unescape(text)
    text = WHITESPACE.sub(" ", text)
    text = EMPTY_PARENS_S.sub("", text)
    text = SPACE_BEFORE_PUNCTUATION_S.sub(r"\1", text)
    text = SPACE_AFTER_PAREN_S.sub("(", text)
    text = WHITESPACE.sub(" ", text)
    plain, breaks = _strip_sentinels(text, links)
    return plain, breaks, links


def _strip_sentinels(text: str, links: list[Link]) -> tuple[str, list[int]]:
    """Remove sentinels, collapse the whitespace they leave and map prose link spans to the clean text."""
    out: list[str] = []
    breaks: list[int] = []
    open_links: list[int] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == OPEN:
            j = text.index(MID, i)
            k = int(text[i + 1:j])
            links[k].start = len(out)
            open_links.append(k)
            i = j + 1
            continue
        if ch == CLOSE:
            if open_links:
                k = open_links.pop()
                links[k].end = len(out)
            i += 1
            continue
        if ch == BREAK:
            breaks.append(len(out))
            i += 1
            continue
        if ch.isspace() and (not out or out[-1] == " "):
            i += 1
            continue
        out.append(" " if ch.isspace() else ch)
        i += 1
    while out and out[-1] == " ":
        out.pop()
    lead = 0
    while lead < len(out) and out[lead] == " ":
        lead += 1
    plain = "".join(out[lead:])
    for link in links:
        if link.kind == "prose":
            link.start = min(max(link.start - lead, 0), len(plain))
            link.end = min(max(link.end - lead, link.start), len(plain))
    return plain, sorted({min(max(b - lead, 0), len(plain)) for b in breaks})


def split_sections(wikitext: str) -> list[tuple[int, str, str]]:
    """(level, heading title, raw body); the lead is level 0 with an empty title.

    The lead boundary is data.wikitext.lead_section on the raw text (the v1 intro rule). After the lead, comments and
    non-wikitext extension tags are masked while headings are searched, so a commented-out heading or a comment
    that spans a heading never splits a section; a comment left open in the lead swallows the text up to its end.
    """
    lead = lead_section(wikitext)
    rest = wikitext[len(lead):]
    if lead.rfind("<!--") > lead.rfind("-->"):
        end = rest.find("-->")
        rest = rest[end + 3:] if end >= 0 else ""
    masked = rest
    for pattern in (COMMENT, NON_WIKITEXT):  # same length, so heading offsets stay valid in rest
        masked = pattern.sub(lambda m: re.sub(r"\S", " ", m.group(0)), masked)
    out = [(0, "", lead)]
    matches = list(HEADING.finditer(masked))
    for i, m in enumerate(matches):
        nxt = matches[i + 1] if i + 1 < len(matches) else None
        line = m.group(0).strip()
        level = min(len(line) - len(line.lstrip("=")), len(line) - len(line.rstrip("=")))
        title = to_plain_text(line[level:len(line) - level].strip())
        out.append((level, title, rest[m.end():nxt.start() if nxt else len(rest)]))
    return out


def sentences(text: str, breaks: Iterable[int]) -> list[tuple[int, int]]:
    """(start, end) sentence spans: line breaks and sentence-final punctuation followed by an upper-case start."""
    cuts = {0, len(text)} | set(breaks)
    cuts |= {m.end() for m in SENTENCE_END.finditer(text)}
    edges = sorted(cuts)
    spans = []
    for a, b in zip(edges, edges[1:], strict=False):
        while a < b and text[a] == " ":
            a += 1
        e = b
        while e > a and text[e - 1] == " ":
            e -= 1
        if e > a:
            spans.append((a, e))
    return spans


def parse_article(wikitext: str) -> list[Section]:
    sections = []
    for level, title, body in split_sections(wikitext):
        plain, breaks, links = linearize(body)
        sections.append(Section(level, title, plain, breaks, links))
    return sections


def intro_section(sections: list[Section]) -> int:
    """Index of the section data.wikitext.intro_text uses: the lead, or the first section if the lead is empty."""
    return 0 if sections[0].text or len(sections) == 1 else 1


def template_source(wikitext: str) -> str:
    """What a template contributes when transcluded: <onlyinclude> parts if any, otherwise without <noinclude>."""
    only = ONLYINCLUDE.findall(wikitext)
    text = "".join(only) if only else NOINCLUDE.sub("", wikitext)
    return INCLUDEONLY_TAG.sub("", text)


# ---------------------------------------------------------------- title resolution

class Resolver:
    """Link title -> game node (redirects resolved like the graph build); -2 other article, -1 unresolved."""

    def __init__(self, title_to_page: dict[str, int], page_to_node: dict[int, int]):
        self.title_to_page, self.page_to_node = title_to_page, page_to_node

    def __call__(self, raw: str) -> int:
        page = self.title_to_page.get(normalize_title(raw))
        if page is None:
            return -1
        return self.page_to_node.get(page, -2)

    @classmethod
    def from_dump(cls, page_ids: np.ndarray) -> "Resolver":
        from data.trwiki import dump_path
        from data.trwiki_graph import load_pages, load_redirects

        title_to_id, redirect_ids = load_pages(dump_path("page"))
        redirects = load_redirects(dump_path("redirect"), title_to_id, redirect_ids)
        title_to_page = {}
        for title, page in title_to_id.items():
            final = redirects.get(page) if page in redirect_ids else page
            if final is not None:
                title_to_page[title.replace("_", " ")] = final
        return cls(title_to_page, {int(p): i for i, p in enumerate(page_ids.tolist())})


# ---------------------------------------------------------------- chunk storage

def _blob(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    data = [t.encode("utf-8") for t in texts]
    offsets = np.zeros(len(data) + 1, dtype=np.int64)
    np.cumsum([len(d) for d in data], out=offsets[1:])
    return np.frombuffer(b"".join(data), dtype=np.uint8), offsets


def unblob(data: np.ndarray, offsets: np.ndarray) -> list[str]:
    raw = data.tobytes()
    return [raw[a:b].decode("utf-8") for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True)]


class ArticleChunk:
    """Accumulates parsed articles; only sentences that carry at least one resolved game link keep their text."""

    def __init__(self):
        self.pages, self.page_stats = [], []
        self.sec = defaultdict(list)
        self.sent = defaultdict(list)
        self.link = defaultdict(list)
        self.trans_page, self.trans_name = [], []

    def add(self, node: int, page_id: int, wikitext: str, resolve: Resolver) -> None:
        sections = parse_article(wikitext)
        total = sum(len(s.text) for s in sections) + max(len(sections) - 1, 0)
        offset, counts = 0, np.zeros(4, dtype=np.int64)  # raw links: game, other article, unresolved, sentences
        order = 0
        for si, s in enumerate(sections):
            self.sec["page"].append(node)
            self.sec["index"].append(si)
            self.sec["level"].append(s.level)
            self.sec["title"].append(s.title)
            spans = sentences(s.text, s.breaks)
            starts = [a for a, _ in spans]
            counts[3] += len(spans)
            sent_of = {}
            for link in s.links:
                dst = resolve(link.target)
                if link.kind != "template_arg":
                    counts[0 if dst >= 0 else 1 if dst == -2 else 2] += 1
                if dst < 0:
                    continue
                sentence = -1
                if link.kind == "prose":
                    k = bisect.bisect_right(starts, link.start) - 1
                    if k >= 0 and k not in sent_of:
                        sent_of[k] = len(self.sent["page"])
                        self.sent["page"].append(node)
                        self.sent["section"].append(si)
                        self.sent["text"].append(s.text[spans[k][0]:spans[k][1]])
                    sentence = sent_of.get(k, -1)
                self.link["src"].append(node)
                self.link["dst"].append(dst)
                self.link["kind"].append(KIND[link.kind])
                self.link["section"].append(si)
                self.link["sentence"].append(sentence)
                self.link["pos"].append((offset + link.start) / total if link.kind == "prose" and total else np.nan)
                self.link["order"].append(order)
                self.link["template"].append(link.template or "")
                order += 1
            offset += len(s.text) + 1
        for name in transclusions(wikitext):
            self.trans_page.append(node)
            self.trans_name.append(name)
        lead_ok = sections[0].text == to_plain_text(lead_section(wikitext))
        self.pages.append(node)
        self.page_stats.append([page_id, *counts.tolist(), len(sections), intro_section(sections), int(lead_ok)])

    def save(self, path: Path) -> None:
        arrays = {"pages": np.asarray(self.pages, dtype=np.int32),
                  "page_stats": np.asarray(self.page_stats, dtype=np.int64).reshape(-1, 8)}
        for name, values in self.sec.items():
            if name == "title":
                arrays["sec_title_data"], arrays["sec_title_offsets"] = _blob(values)
            else:
                arrays[f"sec_{name}"] = np.asarray(values, dtype=np.int32)
        for name, values in self.sent.items():
            if name == "text":
                arrays["sent_text_data"], arrays["sent_text_offsets"] = _blob(values)
            else:
                arrays[f"sent_{name}"] = np.asarray(values, dtype=np.int32)
        for name, values in self.link.items():
            if name == "template":
                arrays["link_template_data"], arrays["link_template_offsets"] = _blob(values)
            else:
                arrays[f"link_{name}"] = np.asarray(values, dtype=np.float32 if name == "pos" else np.int32)
        arrays["trans_page"] = np.asarray(self.trans_page, dtype=np.int32)
        arrays["trans_name_data"], arrays["trans_name_offsets"] = _blob(self.trans_name)
        _save_atomic(path, arrays)


PAGE_STATS = ("page_id", "links_game", "links_other_article", "links_unresolved", "sentences", "sections",
              "intro_section", "lead_matches_v1")


class TemplateChunk:
    def __init__(self):
        self.ids, self.titles, self.redirects = [], [], []
        self.link_tpl, self.link_dst = [], []
        self.call_tpl, self.call_name = [], []

    def add(self, page_id: int, title: str, redirect: str | None, wikitext: str, resolve: Resolver) -> None:
        k = len(self.ids)
        self.ids.append(page_id)
        self.titles.append(template_name(title) or title)
        self.redirects.append(template_name(redirect) or "" if redirect else "")
        if redirect:
            return
        source = template_source(wikitext)
        for target in {t for t in all_links(source) if "{{{" not in t}:
            node = resolve(target)
            if node >= 0:
                self.link_tpl.append(k)
                self.link_dst.append(node)
        for name in transclusions(source):
            self.call_tpl.append(k)
            self.call_name.append(name)

    def save(self, path: Path) -> None:
        arrays = {"ids": np.asarray(self.ids, dtype=np.int64),
                  "link_tpl": np.asarray(self.link_tpl, dtype=np.int32),
                  "link_dst": np.asarray(self.link_dst, dtype=np.int32),
                  "call_tpl": np.asarray(self.call_tpl, dtype=np.int32)}
        arrays["title_data"], arrays["title_offsets"] = _blob(self.titles)
        arrays["redirect_data"], arrays["redirect_offsets"] = _blob(self.redirects)
        arrays["call_name_data"], arrays["call_name_offsets"] = _blob(self.call_name)
        _save_atomic(path, arrays)


def _save_atomic(path: Path, arrays: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- run

def out_dir() -> Path:
    from nav_sets import nav_root

    return nav_root().joinpath(*OUT)


def _inputs() -> dict:
    from data.trwiki import article_dump_path, dump_path
    from data.trwiki_graph import SUBGRAPH_PATH

    files = {"pages_articles": article_dump_path(), "page": dump_path("page"), "redirect": dump_path("redirect"),
             "subgraph": SUBGRAPH_PATH}
    code = Path(__file__)
    return {"files": {k: {"path": str(v), "size": v.stat().st_size} for k, v in files.items()},
            "code_sha256": {code.name: sha256(code), "wikitext.py": sha256(code.parent / "data" / "wikitext.py")}}


def stage_run(limit_pages: int | None = None) -> None:
    from data.articles import iter_pages
    from data.trwiki import article_dump_path
    from data.trwiki_graph import SUBGRAPH_PATH, Subgraph

    out = out_dir()
    (out / "articles").mkdir(parents=True, exist_ok=True)
    (out / "templates").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    inputs = _inputs()
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["inputs"] != inputs:
            raise ValueError("Inputs or code changed since the completed chunks; refusing to mix versions")
    else:
        manifest = {"inputs": inputs, "article_chunks": [], "template_chunks": [], "complete": False,
                    "runs": []}
    if manifest["complete"]:
        print("Index already complete")
        return
    done_pages, done_templates = set(), set()
    for entry in manifest["article_chunks"]:
        path = out / "articles" / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {path}")
        with np.load(path) as f:
            done_pages.update(f["page_stats"][:, 0].tolist())
    for entry in manifest["template_chunks"]:
        path = out / "templates" / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {path}")
        with np.load(path) as f:
            done_templates.update(f["ids"].tolist())
    for stale in list(out.glob("*/*.tmp.npz")):
        stale.unlink()

    sub = Subgraph.load(SUBGRAPH_PATH)
    started = time.perf_counter()
    resolve = Resolver.from_dump(sub.page_ids)
    print(f"Titles resolved in {time.perf_counter() - started:.0f} s", flush=True)
    node_of = {int(p): i for i, p in enumerate(sub.page_ids.tolist())}
    articles, templates = ArticleChunk(), TemplateChunk()

    def flush(kind: str, chunk) -> None:
        entries = manifest[f"{kind}_chunks"]
        name = f"{kind}_{len(entries):04d}.npz"
        path = out / f"{kind}s" / name
        chunk.save(path)
        entries.append({"file": name, "sha256": sha256(path), "count": len(chunk.pages if kind == "article"
                                                                            else chunk.ids)})
        _write_json(manifest_path, manifest)

    seen = len(done_pages)
    for page in iter_pages(article_dump_path()):
        if page.namespace == MAIN_NS and page.redirect is None and page.id in node_of and page.id not in done_pages:
            articles.add(node_of[page.id], page.id, page.text, resolve)
            seen += 1
            if len(articles.pages) == CHUNK_PAGES:
                flush("article", articles)
                articles = ArticleChunk()
                print(f"{seen} articles indexed, {time.perf_counter() - started:.0f} s", flush=True)
            if limit_pages and seen >= limit_pages:
                break
        elif page.namespace == TEMPLATE_NS and page.id not in done_templates:
            templates.add(page.id, page.title, page.redirect, page.text, resolve)
            if len(templates.ids) == CHUNK_TEMPLATES:
                flush("template", templates)
                templates = TemplateChunk()
    if articles.pages:
        flush("article", articles)
    if templates.ids:
        flush("template", templates)
    indexed = sum(e["count"] for e in manifest["article_chunks"])
    manifest["complete"] = limit_pages is None and indexed == len(sub.page_ids)
    manifest["runs"].append({"seconds": round(time.perf_counter() - started, 1), "argv": sys.argv})
    _write_json(manifest_path, manifest)
    print(f"Indexed {indexed} / {len(sub.page_ids)} articles; complete: {manifest['complete']}")


def _write_json(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- coverage

EDGE_CLASSES = ("prose", "template_call", "other_verified", "template_source", "template_arg", "unresolved")


def classify_edges(edge_keys: np.ndarray, text_keys: np.ndarray, text_masks: np.ndarray,
                   template_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Class of every graph edge (EDGE_CLASSES index) and how many distinct kinds of source it has.

    Keys are u * n_nodes + v. text_keys (unique, sorted) carry a bit mask over KINDS found in u's raw text;
    template_keys (unique, sorted) are the pairs found in the source of the templates u transcludes. Priority:
    prose > template call > table/ref/caption > template source > template parameter value > unresolved.
    """
    mask = np.zeros(len(edge_keys), dtype=np.int64)
    if len(text_keys):
        pos = np.minimum(np.searchsorted(text_keys, edge_keys), len(text_keys) - 1)
        hit = text_keys[pos] == edge_keys
        mask[hit] = text_masks[pos[hit]]
    in_source = np.isin(edge_keys, template_keys, assume_unique=False)
    bits = np.array([1 << k for k in range(len(KINDS))])
    multi = ((mask[:, None] & bits) > 0).sum(axis=1) + in_source
    other = (1 << KIND["table"]) | (1 << KIND["ref"]) | (1 << KIND["caption"])
    cls = np.full(len(edge_keys), 5, dtype=np.int8)
    cls[(mask & (1 << KIND["template_arg"])) > 0] = 4
    cls[in_source] = 3
    cls[(mask & other) > 0] = 2
    cls[(mask & (1 << KIND["template"])) > 0] = 1
    cls[(mask & (1 << KIND["prose"])) > 0] = 0
    return cls, multi.astype(np.int8)


def merge_masks(keys: np.ndarray, kinds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique sorted keys and the OR of 1 << kind over their occurrences."""
    if not len(keys):
        return keys.astype(np.int64), np.zeros(0, dtype=np.int64)
    order = np.argsort(keys, kind="stable")
    k, bits = keys[order], (np.int64(1) << kinds[order].astype(np.int64))
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    return k[starts], np.bitwise_or.reduceat(bits, starts)


def template_closure(titles: list[str], redirects: list[str], links: dict[int, set[int]],
                     calls: dict[int, list[str]], depth: int = TEMPLATE_DEPTH) -> dict[str, set[int]]:
    """Game nodes reachable through a template's own source and its nested templates (redirects followed)."""
    index = {t: i for i, t in enumerate(titles)}

    def target(name: str, hops: int = 0) -> int | None:
        i = index.get(name)
        if i is None or hops > 5:
            return None
        return target(redirects[i], hops + 1) if redirects[i] else i

    memo: dict[tuple[int, int], frozenset[int]] = {}

    def reach(i: int, d: int, stack: frozenset[int]) -> frozenset[int]:
        if (i, d) in memo:
            return memo[(i, d)]
        out = set(links.get(i, ()))
        if d > 0:
            for name in calls.get(i, ()):
                j = target(name)
                if j is not None and j not in stack:
                    out |= reach(j, d - 1, stack | {j})
        memo[(i, d)] = frozenset(out)
        return memo[(i, d)]

    result = {}
    for name in titles:
        i = target(name)
        if i is not None:
            result[name] = set(reach(i, depth, frozenset({i})))
    return result


def stage_report(samples: int = 30) -> None:
    from data.trwiki_graph import SUBGRAPH_PATH, Subgraph

    out = out_dir()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    report_path = out / "coverage.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    sub = Subgraph.load(SUBGRAPH_PATH)
    g, n = sub.graph, len(sub.page_ids)
    started = time.perf_counter()
    stats, keys, kinds, intro_keys, intro_kinds = [], [], [], [], []
    trans: dict[int, list[str]] = defaultdict(list)
    sent_hashes, sent_lengths, sec_titles_all = [], [], []
    for entry in manifest["article_chunks"]:
        path = out / "articles" / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {path}")
        with np.load(path) as f:
            stats.append(np.column_stack([f["pages"], f["page_stats"]]))
            src, dst, kind = f["link_src"].astype(np.int64), f["link_dst"].astype(np.int64), f["link_kind"]
            keys.append(src * n + dst)
            kinds.append(kind)
            intro_of = np.full(n, -1, dtype=np.int64)
            intro_of[f["pages"]] = f["page_stats"][:, 6]
            in_intro = f["link_section"] == intro_of[src]
            intro_keys.append(src[in_intro] * n + dst[in_intro])
            intro_kinds.append(kind[in_intro])
            texts = unblob(f["sent_text_data"], f["sent_text_offsets"])
            sent_hashes.append(np.array([int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(),
                                                        "little") for t in texts], dtype=np.uint64))
            sent_lengths.append(np.array([len(t) for t in texts], dtype=np.int64))
            sec_titles_all += [t for t in unblob(f["sec_title_data"], f["sec_title_offsets"]) if t]
            names = unblob(f["trans_name_data"], f["trans_name_offsets"])
            for u, name in zip(f["trans_page"].tolist(), names, strict=True):
                trans[u].append(name)
    stats = np.concatenate(stats)
    page_cols = ("node",) + PAGE_STATS
    missing = sorted(set(range(n)) - set(stats[:, 0].tolist()))

    t_titles, t_redirects, t_links, t_calls = [], [], defaultdict(set), defaultdict(list)
    for entry in manifest["template_chunks"]:
        path = out / "templates" / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {path}")
        with np.load(path) as f:
            base = len(t_titles)
            t_titles += unblob(f["title_data"], f["title_offsets"])
            t_redirects += unblob(f["redirect_data"], f["redirect_offsets"])
            for k, v in zip(f["link_tpl"].tolist(), f["link_dst"].tolist(), strict=True):
                t_links[base + k].add(v)
            for k, name in zip(f["call_tpl"].tolist(), unblob(f["call_name_data"], f["call_name_offsets"]),
                               strict=True):
                t_calls[base + k].append(name)
    closure = template_closure(t_titles, t_redirects, t_links, t_calls)
    tkeys = [np.fromiter((u * n + v for v in set().union(*(closure.get(m, set()) for m in names))), dtype=np.int64)
             for u, names in trans.items()]
    template_keys = np.unique(np.concatenate(tkeys)) if tkeys else np.zeros(0, dtype=np.int64)

    all_keys, all_kinds = np.concatenate(keys), np.concatenate(kinds)
    text_keys, text_masks = merge_masks(all_keys, all_kinds)
    src_of_edge = np.repeat(np.arange(n, dtype=np.int64), np.diff(g.indptr))
    edge_keys = src_of_edge * n + g.indices.astype(np.int64)
    cls, multi = classify_edges(edge_keys, text_keys, text_masks, template_keys)

    link_bits = sum(1 << KIND[k] for k in LINK_KINDS)
    linked = (text_masks & link_bits) > 0  # pairs written as [[link]] somewhere in u's text
    is_edge = np.isin(text_keys, edge_keys)
    nonedge = text_keys[linked & ~is_edge]
    rng = np.random.default_rng(1018)
    titles = sub.titles

    def describe(key: int, mask: int | None = None) -> dict:
        row = {"source": titles[key // n], "target": titles[key % n]}
        if mask is not None:
            row["kinds"] = [k for b, k in enumerate(KINDS) if mask >> b & 1]
        return row

    pick = rng.choice(len(nonedge), size=min(samples, len(nonedge)), replace=False) if len(nonedge) else []
    nonedge_masks = text_masks[linked & ~is_edge] & link_bits
    examples = [describe(int(nonedge[i]), int(nonedge_masks[i])) for i in pick]
    unresolved = np.flatnonzero(cls == EDGE_CLASSES.index("unresolved"))
    upick = rng.choice(unresolved, size=min(samples, len(unresolved)), replace=False) if len(unresolved) else []
    unresolved_examples = [describe(int(edge_keys[e])) for e in upick]

    # R1 input: outgoing links in the visible intro of each article (u -> v only; never a reverse list)
    ik, ikind = np.concatenate(intro_keys), np.concatenate(intro_kinds)
    prose_pairs = np.unique(ik[ikind == KIND["prose"]])
    template_pairs = np.setdiff1d(np.unique(ik[ikind == KIND["template"]]), prose_pairs)
    counts = np.bincount(prose_pairs // n, minlength=n)
    intro_path = out / "intro_links.npz"
    _save_atomic(intro_path, {"indptr": np.r_[0, np.cumsum(counts)].astype(np.int64),
                              "indices": (prose_pairs % n).astype(np.int32)})

    edge_count = len(edge_keys)
    by_class = {c: int((cls == i).sum()) for i, c in enumerate(EDGE_CLASSES)}
    edge_masks = np.zeros(edge_count, dtype=np.int64)
    pos = np.minimum(np.searchsorted(text_keys, edge_keys), len(text_keys) - 1)
    hit = text_keys[pos] == edge_keys
    edge_masks[hit] = text_masks[pos[hit]]
    hashes = np.concatenate(sent_hashes)
    unique_hashes, first = np.unique(hashes, return_index=True)
    lengths = np.concatenate(sent_lengths)
    report = {
        "articles_indexed": int(len(stats)), "articles_expected": n, "articles_missing": len(missing),
        "complete": bool(manifest["complete"]), "graph_edges": edge_count,
        "edge_classes": by_class, "edge_class_shares": {c: by_class[c] / edge_count for c in EDGE_CLASSES},
        "edges_with_multiple_sources": int((multi > 1).sum()),
        "edges_by_kind_present": {k: int(((edge_masks >> b) & 1).sum()) for b, k in enumerate(KINDS)},
        "edges_in_template_source": int(np.isin(edge_keys, template_keys).sum()),
        "link_occurrences_by_kind": dict(zip(KINDS, np.bincount(all_kinds, minlength=len(KINDS)).tolist(),
                                             strict=True)),
        "raw_link_totals": {c: int(stats[:, i].sum()) for i, c in enumerate(page_cols)
                            if c.startswith(("links", "sentences", "sections"))},
        "mapping_nonedges": int(len(nonedge)), "mapping_nonedge_self": int((nonedge // n == nonedge % n).sum()),
        "mapping_nonedge_by_kind": {k: int(((nonedge_masks >> b) & 1).sum()) for b, k in enumerate(KINDS)},
        "mapping_text_pairs": int(linked.sum()),
        "mapping_text_pairs_by_kind": {k: int(((text_masks >> KIND[k]) & 1).sum()) for k in KINDS},
        "mapping_nonedge_examples": examples, "unresolved_examples": unresolved_examples,
        "unresolved_top_targets": [[titles[int(v)], int(c)] for v, c in
                                   zip(*np.unique(edge_keys[unresolved] % n, return_counts=True), strict=True)
                                   if c >= 0][:0] or _top(edge_keys[unresolved] % n, titles, 25),
        "lead_matches_v1": int(stats[:, page_cols.index("lead_matches_v1")].sum()),
        "intro_from_first_section": int(stats[:, page_cols.index("intro_section")].sum()),
        "link_sentences": int(len(hashes)), "unique_link_sentences": int(len(unique_hashes)),
        "unique_link_sentence_chars": {"mean": float(lengths[first].mean()) if len(first) else 0,
                                       "p50": float(np.median(lengths[first])) if len(first) else 0,
                                       "p95": float(np.percentile(lengths[first], 95)) if len(first) else 0},
        "section_headings": len(sec_titles_all), "unique_section_titles": len(set(sec_titles_all)),
        "intro_links": {"pairs": int(len(prose_pairs)), "articles_with_any": int((counts > 0).sum()),
                        "template_only_pairs_not_used": int(len(template_pairs)), "file_sha256": sha256(intro_path)},
        "templates": {"pages": len(t_titles), "redirects": sum(1 for r in t_redirects if r),
                      "with_game_links": len(t_links), "closure_depth": TEMPLATE_DEPTH},
        "disk_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        "seconds": round(time.perf_counter() - started, 1),
    }
    _write_json(report_path, report)
    print(json.dumps({k: report[k] for k in ("articles_indexed", "edge_classes", "mapping_nonedges",
                                             "unique_link_sentences", "unique_section_titles")}, ensure_ascii=False))


def _top(values: np.ndarray, titles: list[str], k: int) -> list[list]:
    """The k most frequent node ids in values, as [title, count]."""
    ids, counts = np.unique(values, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:k]
    return [[titles[int(ids[i])], int(counts[i])] for i in order]


def stage_sample(n_pages: int) -> None:
    """Mapping check on training articles before the full pass: extracted links against the graph's out-links."""
    import training
    from data.articles import iter_pages
    from data.trwiki import article_dump_path
    from data.trwiki_graph import SUBGRAPH_PATH, Subgraph

    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sample_check.json"
    if path.exists():
        raise FileExistsError(path)
    sub = Subgraph.load(SUBGRAPH_PATH)
    _graph, _articles, _info, meta, splits = training.load_trained("trwiki")
    rng = np.random.default_rng([20261218, 10])
    nodes = np.sort(rng.choice(np.sort(splits["train"]), size=n_pages, replace=False))
    wanted = {int(sub.page_ids[n]): int(n) for n in nodes}
    started = time.perf_counter()
    resolve = Resolver.from_dump(sub.page_ids)
    resolve_seconds = time.perf_counter() - started
    rows = []
    for page in iter_pages(article_dump_path()):
        if page.namespace != MAIN_NS or page.redirect is not None or page.id not in wanted:
            continue
        u = wanted.pop(page.id)
        sections = parse_article(page.text)
        found = defaultdict(set)
        for s in sections:
            for link in s.links:
                v = resolve(link.target)
                if v >= 0:
                    found[link.kind].add(v)
        anywhere = set().union(*(found[k] for k in LINK_KINDS))  # [[link]] syntax only
        neighbors = set(sub.graph.neighbors(u).tolist())
        rows.append({"title": sub.titles[u], "out_links": len(neighbors), "found": len(anywhere),
                     "found_not_edge": sorted(sub.titles[v] for v in anywhere - neighbors - {u}),
                     "edges_found": len(anywhere & neighbors),
                     "edges_found_prose": len(found["prose"] & neighbors),
                     "edges_only_template_arg": len((found["template_arg"] - anywhere) & neighbors),
                     "lead_matches_v1": sections[0].text == to_plain_text(lead_section(page.text))})
        if not wanted:
            break
    record = {"nodes": nodes.tolist(), "seed": [20261218, 10], "pages": rows,
              "precision": sum(r["edges_found"] for r in rows) / max(sum(r["found"] for r in rows), 1),
              "recall": sum(r["edges_found"] for r in rows) / max(sum(r["out_links"] for r in rows), 1),
              "recall_prose": sum(r["edges_found_prose"] for r in rows) / max(sum(r["out_links"] for r in rows), 1),
              "recall_with_template_arg": sum(r["edges_found"] + r["edges_only_template_arg"] for r in rows)
              / max(sum(r["out_links"] for r in rows), 1),
              "lead_matches_v1": sum(r["lead_matches_v1"] for r in rows),
              "resolve_seconds": round(resolve_seconds, 1), "seconds": round(time.perf_counter() - started, 1)}
    _write_json(path, record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("pages", "nodes")}, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--pages", type=int, default=40, choices=range(5, 201), metavar="5-200")
    sub.add_parser("run")
    sub.add_parser("report")
    args = parser.parse_args(argv)
    if args.stage == "sample":
        stage_sample(args.pages)
    elif args.stage == "run":
        stage_run()
    else:
        stage_report()


if __name__ == "__main__":
    main()
