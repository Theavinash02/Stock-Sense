import re
from pathlib import Path

from stocksense.rag import DOCS_DIR, PolicyIndex, load_chunks
from stocksense.simulate import SUPPLIERS


def test_docs_match_simulation_config():
    for path in DOCS_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        name = text.splitlines()[0].lstrip("# ").split("—")[0].strip()
        cfg = SUPPLIERS[name]
        assert int(re.search(r"Minimum order quantity: (\d+)", text).group(1)) == cfg["moq"]
        assert int(re.search(r"Case pack: (\d+)", text).group(1)) == cfg["case_pack"]
        lo, hi = map(int, re.search(r"lead time is (\d+) to (\d+) days", text).groups())
        assert (lo, hi) == cfg["lead_time"]


def test_chunks_have_supplier_and_section():
    chunks = load_chunks()
    assert {c["supplier"] for c in chunks} == set(SUPPLIERS)
    assert all(c["section"] and c["text"] for c in chunks)


def test_search_finds_ordering_terms_for_supplier():
    index = PolicyIndex.build(kind="tfidf")
    hits = index.search("minimum order quantity case pack", k=1, supplier="CleanHome Supply")
    assert hits[0]["supplier"] == "CleanHome Supply"
    assert hits[0]["section"] == "Ordering terms"


def test_search_substitution():
    index = PolicyIndex.build(kind="tfidf")
    assert "Substitution" in index.search("can they send a different brand instead", k=1)[0]["section"]


def test_docs_load_when_os_default_is_not_utf8(monkeypatch):
    # Windows uses cp1252 by default
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, encoding=None: real(self, encoding=encoding or "cp1252"))
    assert {c["supplier"] for c in load_chunks()} == set(SUPPLIERS)
