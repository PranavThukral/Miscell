import re
from collections import Counter

import pytest
from openpyxl.formula.tokenizer import Tokenizer

from miscell.corpus import KINDS, demo_books, evaluate, fingerprint, mutate

ADDR = re.compile(r"^[A-Z]{1,3}[1-9]\d*$")


@pytest.fixture(scope="module")
def books():
    return demo_books()


@pytest.fixture(scope="module")
def mutations(books):
    return {family: mutate(book) for family, book in books.items()}


def assert_valid_book(book):
    assert book
    for key, value in book.items():
        assert isinstance(key, tuple) and len(key) == 2
        sheet, addr = key
        assert isinstance(sheet, str) and sheet
        assert ADDR.match(addr), addr
        assert isinstance(value, (str, int, float, bool))
        assert value != ""
        if isinstance(value, str) and value.startswith("="):
            Tokenizer(value)


def test_demo_books_shape(books):
    assert len(books) >= 12
    for family, book in books.items():
        assert re.match(r"^[a-z][a-z0-9_]*$", family)
        assert_valid_book(book)
        assert len({sheet for sheet, _ in book}) >= 2
        rows = {re.sub(r"[A-Z]", "", addr) for _, addr in book}
        cols = {re.sub(r"\d", "", addr) for _, addr in book}
        assert max(len(rows), len(cols)) >= 8
        formulas = [v for v in book.values() if isinstance(v, str) and v.startswith("=")]
        assert len(formulas) >= 20


def test_demo_formulas_all_evaluate(books):
    for family, book in books.items():
        for key, value in book.items():
            if isinstance(value, str) and value.startswith("="):
                assert evaluate(book, key) is not None, (family, key, value)


def test_demo_has_quoted_sheets_and_cross_sheet_refs(books):
    text = " ".join(v for b in books.values() for v in b.values() if isinstance(v, str))
    assert "'Tax Rates'!" in text and "'P&L'!" in text and "'Price List'!" in text


def test_demo_books_deterministic_and_seeded(books):
    assert demo_books() == books
    other = demo_books(seed=99)
    assert other.keys() == books.keys()
    assert any(other[f] != books[f] for f in books)


def test_fingerprint_stable_across_seeds_and_distinct_across_families(books):
    prints = {f: fingerprint(b) for f, b in books.items()}
    assert len(set(prints.values())) == len(prints)
    for seed in (1, 2, 99):
        assert {f: fingerprint(b) for f, b in demo_books(seed).items()} == prints


def test_fingerprint_ignores_placement_and_constants():
    a = {
        ("S", "A1"): 1,
        ("S", "A2"): 2,
        ("S", "B1"): "=A1*1.5",
        ("S", "B2"): "=A2*1.5",
        ("S", "B3"): "=SUM(B1:B2)",
    }
    shifted = {("Data", f"D{r + 6}"): v for r, v in [(1, 4), (2, 5), (3, 6), (4, 7)]}
    shifted.update({("Data", f"E{r + 6}"): f"=D{r + 6}*2" for r in range(1, 5)})
    shifted[("Data", "E11")] = "=SUM(E7:E10)"
    other_op = dict(a)
    other_op[("S", "B1")] = "=A1+1.5"
    assert fingerprint(a) == fingerprint(shifted)
    assert fingerprint(a) != fingerprint(other_op)
    assert fingerprint({("S", "A1"): "x"}) != fingerprint({("S", "A1"): "y"})


def test_every_mutation_is_one_fault_on_a_copy(books, mutations):
    for family, book in books.items():
        snapshot = dict(book)
        for m in mutations[family]:
            assert m.kind in KINDS
            assert m.book is not book
            diff = {k for k in set(book) | set(m.book) if book.get(k) != m.book.get(k)}
            assert diff == {m.key}, (family, m.kind, diff)
            assert m.before == book[m.key] and m.after == m.book[m.key]
            assert_valid_book({m.key: m.after})
        assert book == snapshot


def test_mutation_coverage_and_budget(mutations):
    total = Counter()
    for family, ms in mutations.items():
        per = Counter(m.kind for m in ms)
        assert len(per) >= 5, (family, per)
        assert max(per.values()) <= 2
        for kind in per:
            keys = [m.key for m in ms if m.kind == kind]
            assert len(keys) == len(set(keys))
        total.update(per)
    assert set(total) == set(KINDS)


def test_mutation_semantics(mutations):
    ms = [m for v in mutations.values() for m in v]
    for m in ms:
        if m.kind == "missing":
            assert not isinstance(m.after, str) or not m.after.startswith("=")
            assert m.silent is True
        else:
            assert isinstance(m.after, str) and m.after.startswith("=")
    assert any(m.silent for m in ms if m.kind != "missing")
    assert any(m.silent is False for m in ms)
    assert any("'" in m.after for m in ms if m.kind == "cross_sheet" or m.kind == "anchor")


def test_mutate_deterministic(books):
    book = books["payroll"]

    def run(s):
        return [(m.kind, m.key, m.after) for m in mutate(book, seed=s)]

    assert run(17) == run(17)
    assert run(17) != run(18)
    assert len(mutate(book, per_kind=1)) <= len(KINDS)
    assert {m.kind for m in mutate(book, kinds=["operator"])} == {"operator"}


def test_mutate_examples():
    book = {
        ("Data", "A1"): 10,
        ("Data", "A2"): 20,
        ("Data", "A3"): 30,
        ("Data", "A4"): "=SUM(A1:A3)",
        ("Data", "B1"): "=A1*'My Rates'!$B$1",
        ("Data", "B2"): "=A2*'My Rates'!$B$1",
        ("My Rates", "B1"): 0.5,
        ("Other", "B1"): 0.25,
    }
    ms = {m.kind: m for m in mutate(book, per_kind=5)}
    assert ms["range"].after in ("=SUM(A1:A2)", "=SUM(A2:A3)")
    assert {m.after for m in mutate(book, per_kind=5, kinds=["cross_sheet"])} <= {
        "=A1*$B$1",
        "=A2*$B$1",
        "=A1*Other!$B$1",
        "=A2*Other!$B$1",
    }
    anchors = {m.key: m for m in mutate(book, per_kind=5, kinds=["anchor"])}
    assert anchors[("Data", "B1")].after == "=A1*'My Rates'!B1"
    assert anchors[("Data", "B1")].silent is True
    assert anchors[("Data", "B2")].after == "=A2*'My Rates'!B2"
    missing = {m.key: m.after for m in mutate(book, per_kind=5, kinds=["missing"])}
    assert missing[("Data", "A4")] == 60


def test_mutate_tolerates_arbitrary_books():
    assert mutate({}) == []
    assert mutate({("S", "A1"): "text", ("S", "A2"): 3}) == []
    odd = {
        ("S", "A1"): "=SUM(A:A)",
        ("S", "A2"): "=FOO(1,2)",
        ("S", "A3"): "=Named*2",
        ("S", "A4"): '="a"&"b"',
        ("S", "A5"): "=1/0",
        ("S", "B1"): "=A2+",
    }
    for m in mutate(odd, per_kind=3):
        assert m.kind in KINDS and m.kind != "missing"
        assert sum(odd.get(k) != m.book.get(k) for k in set(odd) | set(m.book)) == 1
