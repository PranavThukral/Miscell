import json
import subprocess
import sys
from zipfile import ZipFile

from miscell.showcase import MAIN, SAMPLES
from miscell.web import run_audit
from tools.package_browser import MODEL, build

# Runs with only the archive's own copy of the package, the way the page does.
ALONE = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
import miscell
assert Path(miscell.__file__).is_relative_to(root)
from miscell.web import run_audit
print(json.dumps([run_audit(Path(p).read_bytes(), root / sys.argv[2]) for p in sys.argv[3:]]))
"""


def test_archive_audits_like_the_repository(tmp_path):
    with ZipFile(build(tmp_path / "checker.zip")) as archive:
        archive.extractall(tmp_path / "app")
    samples = list(SAMPLES.values())
    run = subprocess.run(
        [sys.executable, "-P", "-c", ALONE, str(tmp_path / "app"), MODEL, *map(str, samples)],
        capture_output=True,
        text=True,
        check=True,
    )
    alone = json.loads(run.stdout)
    for path, found in zip(samples, alone, strict=True):
        expected = run_audit(path.read_bytes(), MAIN)
        # The highlighted copy is a ZIP with the time in it, so it differs on every run.
        assert found.pop("review") and expected.pop("review")
        assert found == json.loads(json.dumps(expected)), path.name


def test_same_sources_give_the_same_archive(tmp_path):
    first, second = build(tmp_path / "a/checker.zip"), build(tmp_path / "b/checker.zip")
    assert first.read_bytes() == second.read_bytes()
