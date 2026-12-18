"""Session 10: the local text and link index. Synthetic wikitext only; no dump or graph files needed."""
import numpy as np

from data.wikitext import intro_text, lead_section, to_plain_text
from nav_text_index import (
    KIND,
    ArticleChunk,
    Resolver,
    _blob,
    all_links,
    brace_spans,
    classify_edges,
    intro_section,
    linearize,
    merge_masks,
    normalize_title,
    parse_article,
    sentences,
    split_sections,
    template_args,
    template_closure,
    template_name,
    template_source,
    tr_ucfirst,
    transclusions,
    unblob,
)

TITLES = {"Ankara": 1, "İstanbul": 2, "Türkiye": 3, "Başkent": 4, "Kızılay": 5, "Ege Denizi": 6, "Mars": 7,
          "Avrupa": 8, "Kapadokya": 9, "Ankara (anlam ayrımı)": 10}
# Page ids -> game nodes; page 10 is an article outside the game graph. "Angora" redirects to Ankara (page 1).
RESOLVE = Resolver({**TITLES, "Angora": 1}, {p: p - 1 for p in range(1, 10)})


def _kinds(text):
    _, _, links = linearize(text)
    return [(RESOLVE(link.target), link.kind) for link in links]


def test_titles_follow_mediawiki_normalisation_with_turkish_capitals():
    assert tr_ucfirst("istanbul") == "İstanbul" and tr_ucfirst("ılgaz") == "Ilgaz" and tr_ucfirst("") == ""
    assert normalize_title(" ege_Denizi#Coğrafya ") == "Ege Denizi"
    assert normalize_title(":Ankara") == "Ankara"
    assert normalize_title("Kızılay&nbsp;") == "Kızılay"
    assert RESOLVE("istanbul") == 1 and RESOLVE("Angora") == 0  # redirect resolves to its article
    assert RESOLVE("Ankara (anlam ayrımı)") == -2  # an article outside the game graph
    assert RESOLVE("Olmayan madde") == -1


def test_display_label_and_anchor_keep_the_visible_text_and_the_target():
    text, _, links = linearize("Başkent [[Ankara#Tarih|başkent şehri]] ve [[istanbul]].")
    assert text == "Başkent başkent şehri ve istanbul."
    assert [(RESOLVE(x.target), x.kind) for x in links] == [(0, "prose"), (1, "prose")]
    first, second = links
    assert text[first.start:first.end] == "başkent şehri" and text[second.start:second.end] == "istanbul"


def test_plain_text_equals_the_v1_cleaner_for_rich_wikitext():
    wiki = ("{{Bilgi kutusu şehir\n| ülke = [[Türkiye]]\n| harita = {{iç|[[Avrupa]]}}\n}}\n"
            "'''Ankara''' <!-- [[Mars]] --> [[Türkiye]]'nin başkentidir.<ref>{{web|[[Kızılay]]}}</ref> "
            "[[Dosya:Ankara.jpg|küçük|[[Kızılay]] meydanı]] [[Kategori:İller]]\n"
            "{| class=wikitable\n| [[Ege Denizi]]\n|}\n* Liste [[Kapadokya]] maddesi\n")
    text, breaks, links = linearize(wiki)
    assert text == to_plain_text(wiki)
    kinds = [(RESOLVE(x.target), x.kind) for x in links]
    assert (2, "template") in kinds and (7, "template") in kinds  # infobox parameter and nested template
    assert (4, "ref") in kinds and (4, "caption") in kinds and (5, "table") in kinds
    assert (2, "prose") in kinds and (8, "prose") in kinds
    assert all(target != 6 for target, _ in kinds)  # the commented-out link is invisible
    assert not [x for x in links if x.target.startswith("Kategori")]
    assert breaks  # line breaks are kept for sentence splitting
    template = next(x for x in links if RESOLVE(x.target) == 2 and x.kind == "template")
    assert template.template == "Bilgi kutusu şehir"


def test_repeated_links_are_kept_as_occurrences_in_order():
    _, _, links = linearize("[[Ankara]] ve yine [[Ankara|başkent]] ile [[Angora]].")
    assert [RESOLVE(x.target) for x in links] == [0, 0, 0]
    assert [x.start for x in links] == sorted(x.start for x in links)


def test_sentences_split_on_punctuation_and_line_breaks():
    text, breaks, links = linearize("Ankara büyük. [[İstanbul]] daha büyük!\n* Ege kıyısı [[Ege Denizi]]")
    spans = sentences(text, breaks)
    assert [text[a:b] for a, b in spans] == ["Ankara büyük.", "İstanbul daha büyük!", "Ege kıyısı Ege Denizi"]
    assert spans[1][0] <= links[0].start < spans[1][1]


def test_sections_and_empty_intro_follow_the_v1_extractor():
    wiki = "{{Bilgi kutusu|x=[[Ankara]]}}\n== Tarih ==\nİlk bölüm [[Türkiye]] ile.\n=== Alt ===\nSon."
    sections = parse_article(wiki)
    assert [(s.level, s.title) for s in sections] == [(0, ""), (2, "Tarih"), (3, "Alt")]
    assert sections[0].text == "" and intro_section(sections) == 1
    assert sections[1].text == intro_text(wiki)
    assert lead_section(wiki).strip() == "{{Bilgi kutusu|x=[[Ankara]]}}"
    full = parse_article("Giriş [[Ankara]].\n== A ==\nMetin.")
    assert intro_section(full) == 0 and full[0].text == intro_text("Giriş [[Ankara]].\n== A ==\nMetin.")


def test_template_names_spans_and_source_rules():
    assert template_name("şablon:bilgi_kutusu  ülke") == "Bilgi kutusu ülke"
    assert template_name("#if:x") is None and template_name("DEFAULTSORT:A") is None
    assert template_name("subst:x") is None and template_name("{{{1}}}") is None
    assert transclusions("{{a|{{b}}}} {{A}} {{#if:1|{{c}}}}") == ["A", "B", "C"]
    assert brace_spans("x {{a|{{b}}}} y {{c}}") == [(2, 13), (16, 21)]
    assert all_links("[[A|[[B]]]] [[Dosya:x.png|küçük|[[C]] yazı]]") == ["A", "B", "Dosya:x.png", "C"]
    src = "[[Ankara]]<noinclude>[[Mars]]</noinclude><includeonly>[[Avrupa]]</includeonly>"
    assert template_source(src) == "[[Ankara]][[Avrupa]]"
    assert template_source("a<onlyinclude>[[Kızılay]]</onlyinclude>b[[Mars]]") == "[[Kızılay]]"


def test_template_closure_follows_nested_calls_and_redirects_without_cycles():
    titles = ["Gezinti", "Alt", "Eski ad", "Döngü"]
    redirects = ["", "", "Gezinti", ""]
    links = {0: {1}, 1: {2}, 3: {4}}
    calls = {0: ["Alt", "Döngü"], 3: ["Gezinti"]}
    closure = template_closure(titles, redirects, links, calls, depth=3)
    assert closure["Gezinti"] == {1, 2, 4} and closure["Eski ad"] == closure["Gezinti"]
    assert closure["Döngü"] == {4, 1, 2}
    assert template_closure(titles, redirects, links, calls, depth=0)["Gezinti"] == {1}


def test_edge_classes_have_a_fixed_priority_and_unresolved_is_never_template():
    n = 10
    edges = np.array([0 * n + 1, 0 * n + 2, 0 * n + 3, 0 * n + 4, 0 * n + 5, 1 * n + 0], dtype=np.int64)
    keys = np.array([1, 1, 2, 3, 3, 4], dtype=np.int64)
    kinds = np.array([KIND["prose"], KIND["template"], KIND["template"], KIND["ref"], KIND["table"],
                      KIND["caption"]])
    text_keys, masks = merge_masks(keys, kinds)
    assert text_keys.tolist() == [1, 2, 3, 4]
    cls, multi = classify_edges(edges, text_keys, masks, np.array([2, 5], dtype=np.int64))
    assert cls.tolist() == [0, 1, 2, 2, 3, 5]
    assert multi.tolist() == [2, 2, 2, 1, 1, 0]
    # A plain template parameter naming the target is weaker evidence than any [[link]] or template source
    keys, masks = merge_masks(np.array([5, 10], dtype=np.int64), np.array([KIND["template_arg"]] * 2))
    cls, _ = classify_edges(edges, keys, masks, np.array([5], dtype=np.int64))
    assert cls.tolist() == [5, 5, 5, 5, 3, 4]


def test_index_stores_only_what_the_page_itself_shows_and_no_reverse_direction():
    # Page Ankara (node 0) links to İstanbul (node 1); İstanbul links back to Ankara only in its own text.
    chunk = ArticleChunk()
    chunk.add(0, 1, "Ankara [[İstanbul]] ile bağlantılıdır. Başka cümle.\n== Tarih ==\nYok.", RESOLVE)
    chunk.add(1, 2, "İstanbul [[Ankara]] ve [[Olmayan]] bağlantısı.", RESOLVE)
    pairs = list(zip(chunk.link["src"], chunk.link["dst"], strict=True))
    assert pairs == [(0, 1), (1, 0)]
    assert chunk.sent["text"] == ["Ankara İstanbul ile bağlantılıdır.", "İstanbul Ankara ve Olmayan bağlantısı."]
    stats = np.asarray(chunk.page_stats)
    assert stats[:, 1].tolist() == [1, 1] and stats[:, 3].tolist() == [0, 1]  # game links, unresolved links
    assert stats[:, 7].tolist() == [1, 1]  # lead text identical to the v1 cleaner
    assert not any(k for k in vars(chunk) if "reverse" in k or "in_link" in k or "distance" in k)


def test_text_blobs_round_trip():
    texts = ["", "Çağrı", "İstanbul ve Ankara"]
    assert unblob(*_blob(texts)) == texts


def test_links_in_non_wikitext_tags_and_comments_are_not_prose():
    wiki = ("Giriş [[Ankara]].\n<timeline>\n text:\"[[Mars]]\"\n</timeline>\n"
            "<!-- eski\n== Gizli ==\n[[Avrupa]] -->\n== Tarih ==\n[[Kızılay]] metni.")
    sections = parse_article(wiki)
    assert [s.title for s in sections] == ["", "Tarih"]  # the commented-out heading opens no section
    found = {(RESOLVE(x.target), x.kind) for s in sections for x in s.links}
    assert found == {(0, "prose"), (4, "prose")}
    assert [t for _, t, _ in split_sections("A\n<!-- açık\n== B ==\n[[Mars]] -->\n== C ==\nx")] == ["", "C"]


def test_template_parameter_values_are_kept_apart_from_links():
    args = template_args("{{Bayraksimge|Brezilya}} {{Kutu|ülke=Türkiye|nüfus=1234|harita={{iç|Mars}}|x=[[Ankara]]}}")
    assert ("Brezilya", "Bayraksimge") in args and ("Türkiye", "Kutu") in args and ("Mars", "İç") in args
    assert all(value not in ("1234", "") and "[[" not in value for value, _ in args)
    _, _, links = linearize("*{{Bayraksimge|Türkiye}} [[Kızılay]] oyuncusu")
    assert {(RESOLVE(x.target), x.kind) for x in links} == {(2, "template_arg"), (4, "prose")}
    chunk = ArticleChunk()
    chunk.add(0, 1, "*{{Bayraksimge|Türkiye}} [[Kızılay]] oyuncusu", RESOLVE)
    assert np.asarray(chunk.page_stats)[0, 1] == 1  # raw link counts ignore parameter values


def test_verbatim_tags_and_split_quote_runs_keep_the_v1_text():
    wiki = "[[Cebir]] <math>x + 2 = 5</math> ve <nowiki>[[Mars]]</nowiki> ''[[Ankara|'Başkent]]'' [[Avrupa|B']]'."
    text, _, links = linearize(wiki)
    assert text == to_plain_text(wiki)
    assert [x.target for x in links] == ["Cebir", "Ankara", "Avrupa"]  # no link record inside <nowiki>
    assert text[links[1].start:links[1].end] == "Başkent"


def test_punctuation_spacing_matches_v1_around_links_and_line_breaks():
    cases = ("kalibre [[.40 S&W]] ve [[.45 ACP|.45]], fişek", "\'\'\'Soul\'\'\' \n, Pixar ( [[Ankara]] ) ( )",
             "Liste:\n* [[Ankara]]\n* [[Mars]] .", "alırlar. \n.")
    for wiki in cases:
        text, _, links = linearize(wiki)
        assert text == to_plain_text(wiki), wiki
        assert all(text[x.start:x.end] for x in links if x.kind == "prose")
