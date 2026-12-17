"""Offline arithmetic checks for the archived public-layout and synthetic results."""

import json
from pathlib import Path

from tools.study_consolidation import hashes


def read(name):
    return json.loads((Path("checkpoints") / (name + ".json")).read_bytes())


def test_studies_share_frozen_inputs_and_screening_totals():
    original = read("consolidation")
    public = read("public-references")
    later = read("rollups")
    assert original["sha256"] == public["sha256"] == later["frozen"]
    assert (
        original["sha256"]["checkpoints/clean-101/model.json"]
        == hashes()["checkpoints/clean-101/model.json"]
    )
    assert public["eligible_layouts"] <= public["screened_layouts"]
    for variant in ("single", "repeated"):
        counts = public[variant]["all"]
        assert counts["cases"] == public["eligible_layouts"]
        for field, n in counts.items():
            assert n == sum(row[field] for kind, row in public[variant].items() if kind != "all")
        narrowed = later["public_" + variant]
        assert narrowed["targets"] == counts["targets"]
        assert narrowed["cases"] == counts["cases"]


def test_generated_totals_include_undetected_mutations_and_controls():
    original = read("consolidation")
    for variant in ("generated", "repeated"):
        c = original[variant]["counts"]
        assert c["union_new_cases"] == c["base_new_cases"] + c["recovered"]
        assert c["faulty_cases"] == c["base_missed"] + c["base_new_cases"]
        for by in ("by_kind", "by_axis", "by_family"):
            for field, n in c.items():
                assert n == sum(row[field] for row in original[variant][by].values())


def test_transfer_does_not_drop_abstentions_or_double_count_overlaps():
    data = read("reference-transfer")
    assert 0 < data["selected"] <= data["screened"]
    repeated = data["results"]["repeated"]
    for method, counts in repeated.items():
        assert counts["trials"] == data["selected"]
        assert counts["full_recovery"] <= counts["new_cases"] <= counts["trials"]
        assert counts["new_hits"] + counts["other_new_flags"] == counts["new_flags"]
        for key, value in counts.items():
            assert sum(s[method][key] for s in data["repeated_by_source"].values()) == value
    assert repeated["combined"]["hits"] <= repeated["mapping"]["hits"] + repeated["rollups"]["hits"]
