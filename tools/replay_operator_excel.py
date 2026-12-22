"""Reproduce a frozen operator checkpoint in desktop Excel without any selection."""

import argparse
import json
from pathlib import Path

import numpy as np

from miscell import engine, operator_features, operators, pretrain
from miscell import operator_study as study


def validated_inputs(source, checkpoint, provenance):
    meta = study._read(source / "collect.json")
    record = study._read(checkpoint / "results.json")
    frozen = record["frozen"]
    previous, cut = operators.load(checkpoint / "model.json")
    study.verify_package(checkpoint, record, pretrain.digest(provenance), cut)
    if {k: v for k, v in meta.items() if k != "layouts"} != record["collection"] or pretrain.digest(
        source / "data.npz"
    ) != frozen["data_sha256"]:
        raise ValueError("Inputs or checkpoint do not match the frozen run")
    saved, _, _ = operators.read_workbook(checkpoint / "Miscell.xlsx")
    np.testing.assert_array_equal(saved.w, previous.w)
    np.testing.assert_array_equal(saved.v, previous.v)
    chosen = record["selection"]["chosen"]
    if any(chosen.get(k) != v for k, v in frozen["settings"].items()):
        raise ValueError("Recipe differs from the frozen settings")
    # Hash checks above permit the LF copy of the CRLF feature source.
    data, _ = study._load(source, check=False)
    x, y = study._training(data, chosen)
    if len(y) != record["training"]["examples"]:
        raise ValueError("Training row count changed")
    return previous, cut, record, x, y, data


def compare(previous, current, cut, data):
    gaps = {
        k: float(np.max(np.abs(getattr(previous, k) - getattr(current, k)))) for k in ("w", "v")
    }
    result = {}
    for split in ("validation", "test"):
        before, after = (study.run_probabilities(net, data, split) for net in (previous, current))

        def calls(probs):
            return np.where(probs.max(axis=1) >= cut, probs.argmax(axis=1), -1)

        delta = float(np.max(np.abs(before - after)))
        changed = int(np.count_nonzero(calls(before) != calls(after)))
        result[split] = dict(
            runs=len(before), changed_decisions=changed, max_probability_difference=delta
        )
        if changed or not np.isfinite(delta) or delta > 1e-9:
            raise ArithmeticError(f"Predictions differ on {split}")
    if any(not np.isfinite(v) or v > 1e-9 for v in gaps.values()):
        raise ArithmeticError("Weights differ from the frozen model")
    return dict(max_weight_difference=gaps, **result)


def replay(source, checkpoint, provenance, out):
    if engine.spreadsheet() != "excel":
        raise ValueError("Set MISCELL_SPREADSHEET=excel for a desktop Excel reproduction")
    previous, cut, record, x, y, data = validated_inputs(source, checkpoint, provenance)
    settings = {k: record["selection"]["chosen"][k] for k in ("seed", "rate", "epochs", "power")}
    out.mkdir(parents=True, exist_ok=False)
    print("Verified frozen inputs. Running desktop Excel on", len(y), "rows.", flush=True)
    model, log = operators.train(x, y, out / "Miscell.xlsx", **settings)
    engine.dump(out / "training.json", log)
    if log["engine"] != "Excel" or log["updates"] != record["training"]["updates"]:
        raise ValueError("Unexpected spreadsheet engine or update count")
    differences = compare(previous, model, cut, data)
    exported = model.export(
        operator_features.NAMES, cut, feature_code_sha256=record["frozen"]["feature_code_sha256"]
    )
    (out / "model.json").write_bytes(
        (json.dumps(exported, indent=2, allow_nan=False) + "\n").encode()
    )
    study.sanitize(out / "Miscell.xlsx", out / "Excel.xlsx")
    saved, _, _ = operators.read_workbook(out / "Excel.xlsx")
    np.testing.assert_array_equal(saved.w, model.w)
    np.testing.assert_array_equal(saved.v, model.v)
    report = dict(
        reference_sha256=record["frozen"]["model_sha256"],
        reference_engine=record["training"]["engine"],
        threshold=cut,
        data_sha256=record["frozen"]["data_sha256"],
        training=log,
        excel_workbook_sha256=pretrain.digest(out / "Excel.xlsx"),
        excel_model_sha256=pretrain.digest(out / "model.json"),
        **differences,
    )
    engine.dump(out / "replay.json", report)
    print(differences)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("outputs/operator/v2"))
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/operator"))
    p.add_argument(
        "--provenance", type=Path, default=Path("outputs/robust/clean-start/provenance.json")
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    replay(args.source, args.checkpoint, args.provenance, args.out)
