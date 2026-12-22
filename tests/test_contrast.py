import json
import os

import numpy as np
import pytest

from miscell import (
    benchmark,
    contrast,
    engine,
    graph_refine,
    graph_study,
    improve,
    pipeline,
    stability,
)


def test_shared_gradient_matches_finite_differences_including_both_contexts():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(7, 9))
    y = rng.integers(0, 2, len(x))
    net = contrast.Contrast(rng.normal(size=(4, 4)) * 0.3, rng.normal(size=13) * 0.5)
    fit = contrast.Contrast(net.w.copy(), net.v.copy())

    def loss():
        z = net.forward(x)[1]
        return (np.logaddexp(0, z) - y * z).mean()

    assert fit.step(x, y, 0.2) == pytest.approx(loss())
    for weights, updated in ((net.w, fit.w), (net.v, fit.v)):
        for i in np.ndindex(weights.shape):
            before = weights[i]
            weights[i] = before + 1e-5
            high = loss()
            weights[i] = before - 1e-5
            low = loss()
            weights[i] = before
            assert (before - updated[i]) / 0.2 == pytest.approx((high - low) / 2e-5, abs=1e-8)


def test_neutral_neighbors_and_masked_ablation_are_exact():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(9, 303))
    parent = engine.initial(101, 32, rng)
    net = contrast.Contrast.from_parent(parent)
    np.testing.assert_allclose(net.forward(x)[2], parent.forward(x[:, :101])[2], atol=1e-13, rtol=0)
    for mode, start in (("references", 101), ("peers", 202)):
        arr = graph_study.views(x, mode)
        assert np.array_equal(arr[:, start : start + 101], arr[:, :101])
        fit = contrast.Contrast.from_parent(parent)
        fit.step(arr, rng.integers(0, 2, len(x)), 0.1)
        lo = 33 if mode == "references" else 65
        np.testing.assert_allclose(fit.v[lo : lo + 32], 0, atol=1e-27, rtol=0)
        np.testing.assert_allclose(fit.forward(arr)[2], fit.forward(x)[2], rtol=0, atol=1e-13)


def test_graph_export_handles_malformed_weights_and_schema(tmp_path):
    m = contrast.Contrast.from_parent(engine.initial(101, 32, np.random.default_rng(15)))
    f = tmp_path / "model.json"
    d = m.export(contrast.FEATURES, 0.49)
    engine.dump(f, d)
    obj, cut, mode = pipeline.load_auditor(f)
    assert cut == 0.49 and mode == contrast.MODE and type(obj) is contrast.Contrast
    assert (
        tuple(json.loads((engine.ASSETS / "contrast.json").read_text())["features"])
        == contrast.FEATURES
    )
    engine.dump(f, dict(d, output=d["output"][:-1]))
    with pytest.raises(ValueError):
        pipeline.load_auditor(f)


def test_graph_sampler_keeps_identical_targets_through_score_ties():
    from types import SimpleNamespace

    rng = np.random.default_rng(23)
    parent = engine.initial(101, 32, rng)
    x = rng.normal(size=(512, 303))
    # The unique cap ignores the added context, even when many cells tie.
    x[256:, :101] = x[:256, :101]
    y = np.tile([0.0, 1.0], 256)
    batch = [benchmark.Prepared(SimpleNamespace(errors={}), "test", range(len(x)), set(), x, y)]
    replay = x[:10], y[:10]
    target, truth = stability.examples(
        graph_study.subset(batch, "cell"), parent, (x[:10, :101], y[:10]), graph_study.RECIPE, 42
    )
    for variant in graph_study.VARIANTS[1:]:
        wide, labels = graph_study.paired_examples(
            graph_study.subset(batch, variant),
            contrast.Contrast.from_parent(parent),
            (graph_study.views(replay[0], variant), replay[1]),
            graph_study.RECIPE,
            42,
        )
        np.testing.assert_array_equal(wide[:, :101], target)
        np.testing.assert_array_equal(labels, truth)


def test_paired_perturbation_preserves_neutral_views_and_rng_state():
    x = np.random.default_rng(3).uniform(-1, 1, (16, 303))
    x[:, 101:202] = x[:, :101]
    y = np.arange(16) % 2
    a, b = np.random.default_rng(9), np.random.default_rng(9)
    target, truth = improve.regularize(x[:, :101], y, a, noise=0.05, drop=0.1)
    wide, labels = graph_refine.perturb(x, y, b, noise=0.05, drop=0.1)
    np.testing.assert_array_equal(wide[:, :101], target)
    np.testing.assert_array_equal(wide[:, 101:202], target)
    np.testing.assert_array_equal(wide[:, 202:], np.tile(x[:, 202:], (3, 1)))
    np.testing.assert_array_equal(labels, truth)
    assert a.random() == b.random()


@pytest.mark.skipif(os.environ.get("MISCELL_TEST_EXCEL") != "1", reason="desktop Excel")
def test_desktop_excel_shared_encoder_roundtrip(tmp_path):
    rng = np.random.default_rng(20)
    x = rng.uniform(-1, 1, (96, 303))
    y = rng.integers(0, 2, len(x))
    m = contrast.Contrast.from_parent(engine.initial(101, 32, rng))
    m.v[33:] = rng.normal(0, 0.1, 64)
    dest = tmp_path / "Miscell.xlsx"
    trained, log = engine.train(x, y, contrast.FEATURES, dest, start_from=m, epochs=3, rate=0.021)
    assert log["parameters"] == 3361
    assert max(log["max_abs_difference"].values()) < 1e-10
    assert isinstance(trained, contrast.Contrast)
    for a, b in ((33, 65), (65, 97)):
        assert np.any(m.v[a:b] != trained.v[a:b])
    recovered = engine.saved_weights(dest, trained)
    np.testing.assert_array_equal(recovered.w, trained.w)
    np.testing.assert_array_equal(recovered.v, trained.v)
