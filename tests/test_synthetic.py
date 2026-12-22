import pytest

from miscell import synthetic
from miscell.corpus import evaluate


@pytest.fixture(scope="module")
def exercises():
    return synthetic.generate()


def _is_formula(v):
    return isinstance(v, str) and v.startswith("=")


def test_count_distinct_and_coverage(exercises):
    assert len(exercises) == 256
    assert len({frozenset(e.book.items()) for e in exercises}) == 256
    assert {e.family for e in exercises} == set(synthetic._FAMILIES)
    assert {e.kind for e in exercises} == set(synthetic.KINDS)
    assert len(synthetic.generate(3, 5)) == 5


def test_one_formula_cell_changed(exercises):
    for e in exercises:
        assert e.book is not e.clean and e.book.keys() == e.clean.keys()
        assert [k for k in e.clean if e.clean[k] != e.book[k]] == [e.target]
        assert _is_formula(e.clean[e.target])
        assert e.target not in e.exceptions and e.target not in e.checks
        assert e.kind == "hardcode" or _is_formula(e.book[e.target])
        assert 40 <= len(e.clean) <= 160


def test_clean_books_are_valid():
    for e in synthetic.generate(seed=5, count=21):  # three of each family
        for key, v in e.clean.items():
            if _is_formula(v):
                assert evaluate(e.clean, key) is not None, (e.family, key, v)
        assert all(evaluate(e.clean, k) == 0 for k in e.checks)
        assert e.exceptions <= e.clean.keys()


def test_silent_flag_matches_evaluation(exercises):
    for e in exercises:
        before, after = evaluate(e.clean, e.target), evaluate(e.book, e.target)
        assert None not in (before, after)
        assert e.silent == (before == after)
    silent = sum(e.silent for e in exercises)
    assert 0.1 * len(exercises) < silent < 0.5 * len(exercises)
    assert len({e.kind for e in exercises if e.silent}) >= 4


def test_deterministic_in_seed():
    def view(xs):
        return [(e.family, e.target, e.kind, sorted(e.book.items())) for e in xs]

    assert view(synthetic.generate(9, 14)) == view(synthetic.generate(9, 14))
    assert view(synthetic.generate(9, 14)) != view(synthetic.generate(10, 14))
