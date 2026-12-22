import json
import os

import numpy as np
import pytest

from miscell import augmented, engine, generalize, pipeline, scale
from miscell.xlsx import read_book


def test_synthetic_controls_do_not_depend_on_new_explanations():
    x, y, stats = scale.synthetic_training(36, seed=891, extended=augmented.PATTERNS)
    wider, labels, details = scale.synthetic_training(36, seed=891, extended=augmented.ROLES)
    np.testing.assert_array_equal(wider[:, : x.shape[1]], x)
    np.testing.assert_array_equal(labels, y)
    assert stats == details


def test_role_schema_matches_template_and_preserves_all_prior_inputs(tmp_path):
    schema = augmented.names(augmented.ROLES)
    assert schema[:101] == augmented.names(augmented.PATTERNS)
    assert list(schema) == json.loads((engine.ASSETS / "roles.json").read_text())["features"]
    model = tmp_path / "model.json"
    engine.dump(
        model, engine.initial(len(schema), 32, np.random.default_rng(6)).export(schema, 0.4)
    )
    assert pipeline.load_auditor(model)[2] == augmented.ROLES
    book = read_book(engine.ASSETS / "Campus.xlsx")
    rows = augmented.extract(book, extended=augmented.ROLES)
    old = augmented.extract(book, extended=augmented.PATTERNS)
    assert rows.keys() == old.keys()
    for k, r in rows.items():
        assert r.values[:101] == old[k].values
        assert len(r.values) == len(schema)
    for key in [("Orders", "G11"), ("Orders", "E14"), ("Orders", "D9")]:
        assert augmented.extract(book, extended=augmented.ROLES, keys={key})[key] == rows[key]


def test_no_refinement_can_win_by_sacrificing_held_out_threshold_or_macro_score():
    start = dict(
        precision=0.9,
        recall=0.5,
        formula_hits=70,
        missing_hits=100,
        serious_hits=42,
        macro_f1=0.65,
        held_out_threshold={"precision": 0.83},
    )
    improved = dict(start, recall=0.6)
    assert not generalize.objections(start, improved)
    for key in ("formula_hits", "missing_hits", "serious_hits", "macro_f1"):
        assert generalize.objections(start, dict(improved, **{key: 0})) == [key]
    assert generalize.objections(start, dict(improved, held_out_threshold={"precision": None})) == [
        "held_out_threshold"
    ]
    assert generalize.objections(start, start) == ["validation"]


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="desktop Excel")
def test_excel_learns_the_final_input(tmp_path):
    schema = augmented.names(augmented.ROLES)
    x = np.zeros((64, len(schema)))
    x[32:, -1] = 1
    parent = engine.initial(len(schema), 32, np.random.default_rng(88))
    fit, log = engine.train(
        x, x[:, -1], schema, tmp_path / "Miscell.xlsx", start_from=parent, epochs=2
    )
    assert np.any(fit.w[:, -1] != parent.w[:, -1])
    assert max(log["max_abs_difference"].values()) < 1e-8
    generalize.verify(tmp_path, fit)
