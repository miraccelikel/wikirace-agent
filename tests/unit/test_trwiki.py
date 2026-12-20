"""SQL dump parser and feasibility pipeline, tested with small dumps that mimic the real dump format."""
import bz2
import gzip

import pytest

from data import articles, sqldump, trwiki_feasibility

HEADER = """-- MySQL dump 10.19  Distrib 10.11.6-MariaDB, for debian-linux-gnu (x86_64)
DROP TABLE IF EXISTS `{t}`;
CREATE TABLE `{t}` (
{cols}
  PRIMARY KEY (`{first}`),
  KEY `{t}_idx` (`{first}`)
) ENGINE=InnoDB DEFAULT CHARSET=binary ROW_FORMAT=COMPRESSED;

LOCK TABLES `{t}` WRITE;
"""

TABLES = {
    "page": (
        ["page_id", "page_namespace", "page_title", "page_is_redirect", "page_is_new", "page_random",
         "page_touched", "page_links_updated", "page_latest", "page_len", "page_content_model", "page_lang"],
        [[
            "(1,0,'A',0,0,0.5,'20261001000000','20261001000000',11,100,'wikitext',NULL)",
            "(2,0,'B',0,1,1e-05,'20261001000000',NULL,12,100,'wikitext',NULL)",
            "(3,0,'C',0,0,0.25,'20261001000000',NULL,13,100,'wikitext',NULL)",
        ], [
            "(4,0,'D',0,0,0.75,'20261001000000',NULL,14,100,'wikitext',NULL)",
            "(5,0,'Bağlantı_R',1,0,0.1,'20261001000000',NULL,15,10,'wikitext',NULL)",
            "(6,0,'R2',1,0,0.2,'20261001000000',NULL,16,10,'wikitext',NULL)",
            "(7,1,'A',0,0,0.3,'20261001000000',NULL,17,10,'wikitext',NULL)",
            "(8,0,'Rock_\\'n\\'_roll',0,0,0.4,'20261001000000',NULL,18,10,'wikitext',NULL)",
            "(9,0,'Ankara_(il),_Türkiye',0,0,0.6,'20261001000000',NULL,19,10,'wikitext',NULL)",
            "(10,0,'Ters\\\\bölü',0,0,0.7,'20261001000000',NULL,20,10,'wikitext','tr')",
        ]],
    ),
    "linktarget": (
        ["lt_id", "lt_namespace", "lt_title"],
        [["(10,0,'B')", "(11,0,'Bağlantı_R')", "(12,0,'Yok')", "(13,1,'A')", "(14,0,'Rock_\\'n\\'_roll')"],
         ["(15,0,'Ankara_(il),_Türkiye')", "(16,0,'A')", "(17,0,'R2')", "(18,0,'D')", "(19,0,'C')",
          "(20,0,'Ters\\\\bölü')"]],
    ),
    "pagelinks": (
        ["pl_from", "pl_from_namespace", "pl_target_id"],
        [["(1,0,10)", "(1,0,11)", "(1,0,17)", "(1,0,12)", "(1,0,13)", "(2,0,14)", "(2,0,15)"],
         ["(3,0,16)", "(3,0,11)", "(7,1,10)", "(5,0,19)", "(8,0,16)", "(9,0,18)", "(4,0,16)", "(10,0,16)"]],
    ),
    "redirect": (
        ["rd_from", "rd_namespace", "rd_title", "rd_interwiki", "rd_fragment"],
        [["(5,0,'C','','')", "(6,0,'Bağlantı_R',NULL,NULL)"]],
    ),
}

# In current dumps each row is on its own line; in older dumps a statement is a single line
ONE_ROW_PER_LINE = {"page", "pagelinks"}


@pytest.fixture
def dump_dir(tmp_path):
    for table, (columns, inserts) in TABLES.items():
        text = HEADER.format(
            t=table, cols="\n".join(f"  `{c}` int(8) NOT NULL," for c in columns), first=columns[0]
        )
        for rows in inserts:
            if table in ONE_ROW_PER_LINE:
                text += f"INSERT INTO `{table}` VALUES\n" + ",\n".join(rows) + ";\n"
            else:
                text += f"INSERT INTO `{table}` VALUES " + ",".join(rows) + ";\n"
        text += "UNLOCK TABLES;\n"
        with gzip.open(tmp_path / f"{table}.sql.gz", "wt", encoding="utf-8") as f:
            f.write(text)
    return tmp_path


def test_read_columns(dump_dir):
    assert sqldump.read_columns(dump_dir / "redirect.sql.gz") == TABLES["redirect"][0]


def test_rows_in_both_insert_formats_with_escapes(dump_dir):
    rows = list(sqldump.iter_rows(dump_dir / "page.sql.gz"))
    assert len(rows) == 10
    assert rows[0] == (1, 0, "A", 0, 0, 0.5, "20261001000000", "20261001000000", 11, 100, "wikitext", None)
    titles = [r[2] for r in rows]
    assert titles[7:] == ["Rock_'n'_roll", "Ankara_(il),_Türkiye", "Ters\\bölü"]
    redirects = list(sqldump.iter_rows(dump_dir / "redirect.sql.gz", ["rd_from", "rd_interwiki"]))
    assert redirects == [(5, ""), (6, None)]


def test_int_chunks_select_columns(dump_dir):
    chunks = list(sqldump.iter_int_chunks(dump_dir / "pagelinks.sql.gz", ["pl_target_id", "pl_from"]))
    assert chunks[0][0].tolist() == [10, 1]
    assert sum(len(c) for c in chunks) == 15


def test_missing_column_is_reported(dump_dir):
    with pytest.raises(ValueError, match="beklenen sütunlar yok"):
        list(sqldump.iter_rows(dump_dir / "page.sql.gz", ["page_title", "page_restrictions"]))


def test_wrong_value_count_is_an_error(tmp_path):
    path = tmp_path / "bad.sql.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(HEADER.format(t="t", cols="  `a` int,\n  `b` int,", first="a") + "INSERT INTO `t` VALUES (1,2),(3);\n")
    with pytest.raises(ValueError, match="2 sütun beklenirken 1 değer"):
        list(sqldump.iter_rows(path))


def test_feasibility_builds_the_expected_graph(dump_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(trwiki_feasibility, "dump_path", lambda table: dump_dir / f"{table}.sql.gz")
    monkeypatch.setattr(trwiki_feasibility, "missing_dumps", lambda: [])
    monkeypatch.setattr(trwiki_feasibility, "DATA_DIR", tmp_path)
    monkeypatch.setattr(trwiki_feasibility, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(trwiki_feasibility, "SUBGRAPH_SIZE", 5)
    monkeypatch.setattr(trwiki_feasibility, "N_SAMPLES", 2)
    trwiki_feasibility.main()

    lines = (tmp_path / "out" / "links.tsv").read_text(encoding="utf-8").splitlines()
    edges = {tuple(line.split("\t")) for line in lines if not line.startswith("#")}
    # Full graph: A->B, A->C (one link from two separate redirects), B->Rock, B->Ankara, C->A, Rock->A,
    # Ankara->D, D->A, Ters->A. The red link, the other namespace, the link from a redirect page and the
    # self-link (C->Bağlantı_R->C) are dropped. Top 5 by in-links: A(4), then by page id B, C, D, Rock.
    assert edges == {("A", "B"), ("A", "C"), ("B", "Rock_'n'_roll"), ("C", "A"), ("Rock_'n'_roll", "A"), ("D", "A")}


ARTICLES_XML = """<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" xml:lang="tr">
  <siteinfo><sitename>Vikipedi</sitename></siteinfo>
  <page>
    <title>Cengiz Han</title><ns>0</ns><id>10</id>
    <revision><id>99</id><text bytes="40" xml:space="preserve">'''Cengiz Han''' bir [[Moğol]] hükümdarıdır.

== Hayatı ==</text></revision>
  </page>
  <page>
    <title>Temuçin</title><ns>0</ns><id>11</id><redirect title="Cengiz Han" />
    <revision><id>100</id><text xml:space="preserve">#YÖNLENDİRME [[Cengiz Han]]</text></revision>
  </page>
  <page>
    <title>Vikipedi:Hakkında</title><ns>4</ns><id>12</id>
    <revision><id>101</id><text xml:space="preserve" /></revision>
  </page>
</mediawiki>
"""


def test_iter_pages_reads_the_article_dump(tmp_path):
    path = tmp_path / "pages-articles.xml.bz2"
    with bz2.open(path, "wt", encoding="utf-8") as f:
        f.write(ARTICLES_XML)
    pages = list(articles.iter_pages(path))
    assert [(p.id, p.namespace, p.title, p.redirect) for p in pages] == [
        (10, 0, "Cengiz Han", None),
        (11, 0, "Temuçin", "Cengiz Han"),
        (12, 4, "Vikipedi:Hakkında", None),
    ]
    assert pages[0].text.startswith("'''Cengiz Han''' bir [[Moğol]]") and "== Hayatı ==" in pages[0].text
    assert pages[2].text == ""
