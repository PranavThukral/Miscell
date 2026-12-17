"""Command line entry point."""

import argparse
import subprocess
from pathlib import Path

from .engine import ASSETS
from .pipeline import audit, run


def main():
    p = argparse.ArgumentParser(
        prog="cellf", description="Excel-trained spreadsheet anomaly detection"
    )
    actions = p.add_subparsers(dest="command", required=True)
    preferred = next(
        (
            path
            for path in (Path("outputs/real/model.json"), Path("outputs/demo/model.json"))
            if path.is_file()
        ),
        ASSETS / "context-model.json",
    )
    train = actions.add_parser(
        "train", help="train in desktop Excel, validate, then run the benchmark"
    )
    train.add_argument(
        "--corpus", type=Path, help="folder of source .xlsx files (default: generated fixtures)"
    )
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--out", type=Path, default=Path("outputs/demo"))
    check = actions.add_parser(
        "audit", help="score a workbook locally and write a highlighted copy"
    )
    check.add_argument("file", type=Path)
    check.add_argument("--model", type=Path, default=preferred)
    check.add_argument("--out", type=Path, default=Path("outputs/audit"))
    check.add_argument(
        "--operator-model",
        type=Path,
        help="optional second network that checks copied runs for a different operator",
    )
    web = actions.add_parser("serve", help="run the private local upload and review demo")
    web.add_argument("--model", type=Path, default=preferred)
    web.add_argument("--port", type=int, default=8765)
    web.add_argument(
        "--operator-model",
        type=Path,
        help="optional second network that checks copied runs for a different operator",
    )
    bench = actions.add_parser("benchmark", help="train in Excel with labeled EUSES workbooks")
    bench.add_argument("--cache", type=Path, default=Path("outputs/research"))
    bench.add_argument(
        "--fetch", action="store_true", help="download the pinned public data and BIFF reader"
    )
    bench.add_argument("--out", type=Path, default=Path("outputs/real"))
    bench.add_argument("--baseline", type=Path, default=Path("outputs/demo/model.json"))
    cv = actions.add_parser(
        "cross-validate", help="check robustness on five development folds in Excel"
    )
    cv.add_argument("--cache", type=Path, default=Path("outputs/research"))
    cv.add_argument("--out", type=Path, default=Path("outputs/validation"))
    cv.add_argument("--baseline", type=Path, default=Path("outputs/demo/model.json"))
    cv.add_argument("--table", action="store_true", help="use all 89 table-context inputs")
    args = p.parse_args()
    try:
        if args.command == "cross-validate":
            from .benchmark import cross_validate

            m = cross_validate(
                args.cache, args.out, args.baseline, extended="table" if args.table else True
            )["pooled"]
            print(
                f"Development only  {m['tp']}/{m['labels']} labels found, {m['fp']} unmatched flags"
            )
            print(f"Output in {args.out}")
            return
        if args.command == "serve":
            from .web import serve

            return serve(args.model, args.port, args.operator_model)
        if args.command == "benchmark":
            from .benchmark import benchmark

            results = benchmark(args.cache, args.out, args.baseline, fetch=args.fetch)
            for key in ("baseline", "test"):
                m = results[key]
                print(f"{key}  {m['tp']}/{m['labels']} labels found, {m['fp']} unmatched flags")
            print(f"Output in {args.out}")
            return
        if args.command == "train":
            report = run(args.corpus, args.out, seed=args.seed, epochs=args.epochs)
            log = report["training"]
            print(f"Excel trained {log['parameters']} parameters over {log['updates']} updates.")
            print(f"Loss {log['loss'][0]:.5f} -> {log['loss'][-1]:.5f}")
            print("Excel vs NumPy max absolute error", max(log["max_abs_difference"].values()))
            for key in ["test", "neighbor_rule"]:
                c = report[key]["counts"]
                print(
                    f"{key}  {c['tp']}/{c['fault_trials']} injected faults, {c['fp']} other flags"
                )
            if args.corpus is not None:
                print("Original files are assumed clean. Other flags need manual review.")
                return
            result = audit(ASSETS / "Campus.xlsx", args.out / "model.json", args.out)
        else:
            result = audit(args.file, args.model, args.out, args.operator_model)
        print(
            f"{result['source']}  {result['scored']}/{result['candidates']} candidates scored, "
            f"{len(result['findings'])} flagged."
        )
        for item in result["findings"][:10]:
            print(
                f"  {item['sheet']}!{item['address']}  {item['score']:.4f}  "
                + " / ".join(item["evidence"][:2])
            )
        if "operator" in result:
            found = result["operator"]["findings"]
            scope = result["operator"]["coverage"]
            print(
                f"Operator network  Checked {scope['cells']} cells in {scope['runs']} copied runs. "
                f"Flagged {len(found)} cells. No edits made."
            )
            for item in found[:10]:
                print(
                    f"  {item['sheet']}!{item['address']}  {item['score']:.4f}  "
                    f"{item['observed_operator']} -> {item['proposed_operator']}  "
                    f"proposed {item['proposed_formula']}"
                )
        print(f"Output in {args.out}")
    except (OSError, ValueError, KeyError, ArithmeticError, subprocess.SubprocessError) as e:
        p.exit(1, f"cellf: {e}\n")
