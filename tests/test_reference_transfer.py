from tools import reference_transfer as tr


def test_existing_flags_do_not_count_as_discoveries_or_new_false_alarms():
    c = tr.paired({"a", "b"}, {"a", "c", "d"}, {"a", "c"})
    assert c["original_flags"] == 2 and c["original_alarms"] == 1
    assert c["hits"] == 2 and c["new_hits"] == 1
    assert c["new_flags"] == 2 and c["other_new_flags"] == 1
    assert c["new_cases"] == 1 and c["full_recovery"] == 0


def test_selection_only_consults_source_cases(monkeypatch):
    calls = []

    def select(job):
        layout, recs = job
        calls.append((layout, recs[0]["id"]))
        return None if recs[0]["id"] == "a" else ("book",)

    monkeypatch.setattr(tr.study, "select", select)
    assert tr._choose(("L", [{"id": "c"}, {"id": "a"}, {"id": "b"}])) == ("L", "b")
    assert calls == [("L", "a"), ("L", "b")]


def test_retains_both_undetected_cases(monkeypatch):
    monkeypatch.setattr(
        tr.study, "select", lambda _: ({"x": 1, "y": 2}, {"x": 2, "y": 3}, "x", "source")
    )
    monkeypatch.setattr(tr, "_independent_flags", lambda book: {"a": set()})
    result, _ = tr._score(None)
    assert result["single"]["a"]["targets"] == 1
    assert result["repeated"]["a"]["targets"] == 2
    assert result["repeated"]["a"]["new_cases"] == 0
