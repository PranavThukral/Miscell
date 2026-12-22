"""Collect aggregate research results. Exclude raw workbook data and per-book records."""

import argparse
from pathlib import Path

from miscell import engine, pretrain
from miscell.generalize import _read
from tools.compare_scale import verify_workbook


def collect(folder, checkpoints):
    data = _read(folder / "clean-start/provenance.json")
    training = _read(folder / "clean-start/training.json")
    blocks = _read(folder / "blocks.json")
    masked = _read(folder / "masked-operator.json")
    sha = pretrain.digest(folder / "clean-start/provenance.json")
    if masked["provenance_sha256"] != sha:
        raise ValueError("Heading pilot used different data")
    study = dict(
        pretraining=dict(
            layouts=data["distinct_layouts"],
            excluded=data["external_exclusions"]["removed"],
            annotated_rows=data["annotated_rows"],
            provenance_sha256=sha,
            training=training,
        ),
        validation_rule="Set each threshold for maximum recall at >=90% validation precision.",
        folds_rule="Worst over three seeds of the mean of pooled F1, mean layout F1 and mean layout average precision.",
        folds={},
        runs={},
        external_rule="Listed cells only. No external precision estimate. Unscored labels count as misses.",
        repair_candidates=_read(folder / "repair-coverage.json"),
        matched_synthetic=blocks,
        masked_operator=masked,
    )
    for variant, row in _read(folder / "contrast2/folds.json").items():
        study["folds"][variant] = dict(
            rank=row["rank"],
            trials=[dict(seed=t["seed"], metrics=t["metrics"]) for t in row["trials"]],
        )
    for name, dirname in (
        ("cell", "control"),
        ("both", "contrast2"),
        ("clean-101", "final"),
        ("contrast", "contrast-refined"),
    ):
        run = folder / dirname
        frozen = _read(run / "frozen.json")
        report = _read(run / "report.json")
        external = _read(run / "external.json")
        model = run / "model.json"
        if (
            report["frozen"] != frozen
            or frozen["model_sha256"] != pretrain.digest(model)
            or frozen["provenance_sha256"] != sha
            or external["model_sha256"] != frozen["model_sha256"]
            or external["threshold"] != frozen["threshold"]
            or report["test"]["threshold"] != frozen["threshold"]
        ):
            raise ValueError("Mismatched evaluation inputs")
        brief = dict(
            original_sha256=frozen["model_sha256"],
            validation=frozen["validation"],
            benchmark={k: v for k, v in report["test"].items() if k != "by_book"},
            mean_layout_f1=report["metrics"]["mean_layout_f1"],
            external=external["corpora"],
        )
        if name in ("clean-101", "contrast"):
            dest = checkpoints / name
            portable = dest / "model.json"
            verify_workbook(portable)
            if (
                _read(portable) != _read(model)
                or pretrain.digest(portable) != blocks["model_sha256"][name]
            ):
                raise ValueError("Packaged weights changed")
            brief["workbook_sha256"] = pretrain.digest(dest / "Miscell.xlsx")
            brief["model_sha256"] = pretrain.digest(portable)
            base = (
                _read(run / "base/training.json")[0]["training"]
                if name == "clean-101"
                else _read(folder / "contrast2/training.json")
            )
            logs = _read((run / "refinement" if name == "clean-101" else run) / "parity.json")
            brief["supervised_training"] = [base, *(log["excel"] for log in logs)]
        study["runs"][name] = brief
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("outputs/robust"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Existing report")
    engine.dump(args.out, collect(args.folder, args.checkpoints))
