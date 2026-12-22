from collections import Counter

import numpy as np
import pytest

from miscell import augmented, engine, replay


def records():
    return [
        dict(id=str(i), layout=f"{i:016x}", actual_layout=f"{i:016x}", cells=30)
        for i in range(1, 7)
    ]


def test_replay_selection_is_deterministic_and_uses_separate_training_layouts():
    books = records()
    books.append(dict(books[0], id="copy"))
    books[1]["cells"] = 2501
    chosen = replay.select(books, set(), 5)
    assert chosen == replay.select(reversed(books), set(), 5)
    assert len({b["actual_layout"] for b in chosen}) == 5
    assert all(b["cells"] <= 2500 for b in chosen)
    with pytest.raises(ValueError, match="Too few"):
        replay.select(books, set(), 6)
    with pytest.raises(ValueError, match="held-out"):
        replay.select(books, {books[0]["layout"]}, 5)
    books[0].update(layout="000000000000000a", actual_layout="000000000000000a")
    with pytest.raises(ValueError, match="held-out"):
        replay.select(books, set(), 5)


def test_replay_uses_the_whole_book_without_changing_it():
    book = {("S", f"A{i}"): i for i in range(1, 21)}
    book.update({("S", f"B{i}"): f"=A{i}*4" for i in range(1, 21)})
    before = book.copy()
    key, expected, value = replay.challenge.inject(book, 17)
    kind, x0, x1 = replay.example(book, 17)
    assert book == before and expected == kind
    assert x0 == augmented.extract(book, extended=augmented.TABLE)[key].values
    assert x1 == augmented.extract({**book, key: value}, extended=augmented.TABLE)[key].values
    assert x0 != x1
    assert replay.example({("S", "A1"): 1}, 17) is None


def test_replay_includes_only_scorable_distinct_pairs(tmp_path, monkeypatch):
    source = dict(manifest="manifest.jsonl", reserved_challenge=True, books=records())
    path = tmp_path / "provenance.json"
    engine.dump(path, dict(source, manifest_sha256="mismatch"))
    monkeypatch.setattr(replay.scale, "read_manifest", lambda _: ([], 0, "verified"))
    with pytest.raises(ValueError, match="original"):
        replay.build(tmp_path, set(), 6, 1)
    engine.dump(path, dict(source, manifest_sha256="verified"))
    pairs = [None, ("anchor", [1], [1])] + [("operator", [0], [1])] * 4
    monkeypatch.setattr(replay, "_job", lambda _: pairs.pop())
    x, y, summary = replay.build(tmp_path, set(), 6, 1)
    assert np.array_equal(x[:, 0], y)
    assert y.sum() == summary["used"] == 4
    assert summary["identical"] == summary["unscorable"] == 1
    assert Counter(summary["books"].values()) == summary["by_kind"] == {"operator": 4}
