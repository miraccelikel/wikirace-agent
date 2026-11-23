"""Extracts the lead section of wikitext as plain text (Phase 3, item 3).

The lead section is the part before the first section heading ("== Tarihçe =="). When
converting to plain text, templates ({{...}}, possibly nested), tables ({| ... |}),
footnotes (<ref>...</ref>), HTML comments, file and category links and interlanguage
links are dropped; internal links become their display text ([[Ankara|başkent]] ->
başkent) and external links their labels ([https://... label] -> label); bold and
italic markup and HTML tags are removed.
"""
import html
import re

HEADING = re.compile(r"^=+[^=\n].*?=+[ \t]*$", re.MULTILINE)
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
REF_EMPTY = re.compile(r"<ref\b[^>]*/>", re.IGNORECASE)
REF = re.compile(r"<ref\b[^>]*>.*?</ref\s*>", re.IGNORECASE | re.DOTALL)
INNERMOST_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
TABLE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
EXTERNAL_LINK = re.compile(r"\[(?:https?:)?//[^\s\]]+(?:\s+([^\]]*))?\]")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
MAGIC_WORD = re.compile(r"__[A-ZÇĞİÖŞÜ_]+__")
QUOTES = re.compile(r"'{2,}")
LIST_MARKER = re.compile(r"^[*#:;]+\s*", re.MULTILINE)
WHITESPACE = re.compile(r"\s+")
# Leftovers of removed templates and links: empty parentheses, space before punctuation
EMPTY_PARENS = re.compile(r"\(\s*[,;]?\s*\)")
SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:!?)])")
SPACE_AFTER_PAREN = re.compile(r"\(\s+")

# Links whose target starts with one of these prefixes do not enter the text (file, category, ...)
DROPPED_LINK_PREFIXES = {"dosya", "file", "resim", "image", "kategori", "category", "medya", "media"}


def lead_section(wikitext: str) -> str:
    """The wikitext before the first section heading."""
    heading = HEADING.search(wikitext)
    return wikitext[: heading.start()] if heading else wikitext


def _remove_templates(text: str) -> str:
    """Removes nested templates from the inside out."""
    while True:
        text, n = INNERMOST_TEMPLATE.subn("", text)
        if n == 0:
            return text


def _replace_links(text: str) -> str:
    """Turns [[...]] links into their display text, respecting nesting."""
    out, i = [], 0
    while i < len(text):
        start = text.find("[[", i)
        if start == -1:
            out.append(text[i:])
            break
        out.append(text[i:start])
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
        else:  # unclosed link: leave the rest as is
            out.append(text[start:])
            break
        out.append(_link_text(text[start + 2 : j - 2]))
        i = j
    return "".join(out)


def _link_text(inner: str) -> str:
    target = inner.split("|", 1)[0].strip()
    prefix, colon, _ = target.partition(":")
    if colon and prefix.strip().lower() in DROPPED_LINK_PREFIXES:
        return ""  # file or category link
    label = inner.rsplit("|", 1)[1] if "|" in inner else target
    return _replace_links(label)  # if a link is left inside the label


def to_plain_text(wikitext: str) -> str:
    text = COMMENT.sub("", wikitext)
    text = REF_EMPTY.sub("", text)
    text = REF.sub("", text)
    text = _remove_templates(text)
    text = TABLE.sub("", text)
    text = _replace_links(text)
    text = EXTERNAL_LINK.sub(lambda m: m.group(1) or "", text)
    text = HTML_TAG.sub("", text)
    text = MAGIC_WORD.sub("", text)
    text = QUOTES.sub("", text)
    text = LIST_MARKER.sub("", text)
    text = html.unescape(text)
    text = WHITESPACE.sub(" ", text)
    text = EMPTY_PARENS.sub("", text)
    text = SPACE_BEFORE_PUNCTUATION.sub(r"\1", text)
    text = SPACE_AFTER_PAREN.sub("(", text)
    return WHITESPACE.sub(" ", text).strip()


def intro_text(wikitext: str) -> str:
    """Lead section of the article as plain text.

    If the lead is empty (the article starts directly with a heading), the first section is used.
    """
    intro = to_plain_text(lead_section(wikitext))
    if intro:
        return intro
    rest = HEADING.split(wikitext, maxsplit=1)
    return to_plain_text(lead_section(rest[1])) if len(rest) > 1 else ""
