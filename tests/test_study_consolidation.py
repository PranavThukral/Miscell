"""Scoring is based on new flags relative to each detector's own control."""

from tools.study_consolidation import aggregate, paired


def test_existing_flag_receives_no_recovery_credit():
    counts = paired(({"a"}, set()), (set(), {"a"}), {"a"})
    assert counts["base_missed"] == 1
    assert counts["check_new_hits"] == 1
    assert counts["union_new_hits"] == counts["recovered"] == 0


def test_clean_control_is_retained_without_creating_a_miss():
    clean = paired((set(), {"z"}), (set(), {"z"}), set())
    changed = paired((set(), set()), ({"c"}, {"a", "b", "d"}), {"a", "b"})
    result = aggregate([(clean, "clean", "A", "clean"), (changed, "duplicate", "A", "column")])
    c = result["counts"]
    assert c["cases"] == 2 and c["faulty_cases"] == 1
    assert c["targets"] == 2
    assert c["recovered"] == c["base_missed"] == c["added_clean_alarms"] == 1
    assert c["union_new_hits"] == 2 and c["union_new_flags"] == 4
    assert result["by_axis"]["clean"]["base_missed"] == 0
    assert result["by_family"]["A"] == c
