"""The three frozen networks used in the single-workbook demo."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
# Source and portable ZIP keep the examples beside the package. Wheels put them inside.
ROOT = HERE if (HERE / "checkpoints").is_dir() else HERE.parent
MODELS = ROOT / "checkpoints"
MAIN = MODELS / "clean-101/model.json"
PROFILES = {
    "cell": (MAIN, None),
    "graph": (MODELS / "contrast/model.json", None),
    "operator": (MAIN, MODELS / "operator/excel/model.json"),
}
SAMPLES = {
    "/audit/budget": ROOT / "examples/HackathonBudget.xlsx",
    "/audit/one": ROOT / "examples/OneError.xlsx",
    "/audit/repeated": ROOT / "examples/RepeatedError.xlsx",
    "/audit/sample": HERE / "assets/Campus.xlsx",
}
