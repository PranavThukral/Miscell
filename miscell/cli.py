"""Command line entry point."""

import argparse
import subprocess
from pathlib import Path

from .engine import ASSETS
from .pipeline import audit, run
from .showcase import MAIN, PROFILES


def main():
    p = argparse.ArgumentParser(
        prog="miscell", description="Excel-trained spreadsheet anomaly detection"
    )
    actions = p.add_subparsers(dest="command", required=True)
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
    check.add_argument("--model", type=Path, help="override the default cell model")
    check.add_argument(
        "--profile", choices=PROFILES, help="cell (default), graph, or cell plus operator"
    )
    check.add_argument("--out", type=Path, default=Path("outputs/audit"))
    check.add_argument(
        "--operator-model",
        type=Path,
        help="optional second network that checks copied runs for a different operator",
    )
    peers = actions.add_parser(
        "peers",
        help="compare stored numeric series with independent solutions of the same task",
    )
    peers.add_argument("file", type=Path)
    peers.add_argument(
        "--peers", type=Path, required=True, help="folder of other authors' .xlsx solutions"
    )
    peers.add_argument("--model", type=Path, help="override the bundled peer network")
    peers.add_argument("--out", type=Path, default=Path("outputs/peers"))
    rollups = actions.add_parser(
        "rollups", help="review repeated sums across sheets in a single workbook"
    )
    rollups.add_argument("file", type=Path)
    rollups.add_argument(
        "--include-links",
        action="store_true",
        help="also check repeated shifts in cross-sheet references",
    )
    rollups.add_argument("--out", type=Path, default=Path("outputs/rollups"))
    web = actions.add_parser("serve", help="run the private local upload and review demo")
    web.add_argument("--model", type=Path, help="pin a custom model instead of the selector")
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
        if args.command == "rollups":
            from . import rollups

            report = rollups.audit(args.file, args.out, include_links=args.include_links)
            print(report["method"])
            print(f"{report['eligible']} eligible sums. {report['flagged']} flagged cells.")
            if args.include_links:
                print(
                    f"{report['sum_flags']} sum flags and {report['link_flags']} link flags. Counts can overlap."
                )
            print(report["limits"])
            for cell in report["findings"][:10]:
                print(f"  {cell['sheet']}!{cell['address']}  {cell['evidence']}")
            print(f"Output in {args.out}")
            return
        if args.command == "peers":
            from .peer_audit import MODEL, peer_audit

            result = peer_audit(args.file, args.peers, args.out, args.model or MODEL)
            used, cover = result["peers"], result["coverage"]
            print(
                f"{result['source']}  {used['used']}/{used['files']} peer files used "
                f"({used['unreadable']} unreadable, {used['duplicates_excluded']} duplicates). "
                f"Compared {cover['compared_series']}/{cover['series']} numeric series, "
                f"{cover['cells_in_compared_series']}/{cover['stored_numbers']} stored numbers."
            )
            if "note" in cover:
                print(f"Not checked: {cover['note']}")
            if cover["formulas_without_saved_number"]:
                print(
                    f"Not checked: {cover['formulas_without_saved_number']} formulas "
                    "have no saved result."
                )
            print(f"Flagged {len(result['findings'])} runs. No edits made.")
            for item in result["findings"][:10]:
                if item["reason"] == "template":
                    support = (
                        f"{item['peers_with_other_formula_pattern']}/"
                        f"{item['peers_with_formula_vote']} matching peers share an alternative formula"
                    )
                else:
                    support = (
                        f"{item['peers_with_consensus_pattern']}/{item['peers_aligned']} "
                        "aligned peers share the numeric pattern"
                    )
                method = f"score {item['score']:.4f}" if item["uses_score"] else "rule"
                print(
                    f"  {item['sheet']}!{item['range']}  {method}  "
                    f"{item['explanation']} ({support})"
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
            if args.profile and (args.model or args.operator_model):
                p.error("--profile cannot be combined with custom models")
            model, operator = (
                PROFILES[args.profile]
                if args.profile
                else (args.model or MAIN, args.operator_model)
            )
            result = audit(args.file, model, args.out, operator)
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
            unit = "run" if scope["runs"] == 1 else "runs"
            print(
                f"Operator network  Checked {scope['cells']} cells in {scope['runs']} copied {unit}. "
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
        p.exit(1, f"miscell: {e}\n")
