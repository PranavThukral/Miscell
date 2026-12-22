"""Load verified, static inputs to the peer study. Keep the student's labels separate."""

import base64
import gzip
import json
import subprocess
from pathlib import Path

from miscell import pretrain
from miscell.benchmark_data import PARSER, PARSER_SHA, _obtain
from tools import external_labels as ext


def _cached(selected, term, root):
    parser = _obtain(root / "research/xlsx.mjs", PARSER, PARSER_SHA, False)
    decoder = Path(__file__).with_name("peer_cache.mjs")
    archive = ext._archive(root / "external", "info1", "Info1.zip")
    dest = root / "cohort" / (term + ".json.gz")
    stamp = [pretrain.digest(archive), PARSER_SHA, pretrain.digest(decoder), sorted(selected)]
    if dest.exists():
        with gzip.open(dest, "rt", encoding="utf8") as f:
            old, data = json.load(f)
        if stamp == old:
            return data
    z = ext.members(archive)
    payload = [(key, base64.b64encode(z[key]).decode("ascii")) for key in sorted(selected)]
    raw = subprocess.run(
        ["node", str(decoder), str(parser)],
        input=json.dumps(payload).encode(),
        capture_output=True,
        check=True,
        timeout=180,
    )
    data = {k: (c, n) for k, c, n in map(json.loads, raw.stdout.splitlines())}
    if set(data) != selected:
        raise ValueError("Incomplete cache")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf8") as f:
        json.dump([stamp, data], f, allow_nan=False)
    return data


def inputs(term="WS1314", root=Path("outputs")):
    if term not in ("WS1314", "WS1011"):
        raise ValueError("Unknown semester")
    raw = {}
    for item in sorted(
        ext.read_external("info1", root / "external", merge=False).values(),
        key=lambda x: (x.attrs["version"], x.member),
    ):
        if item.group.split("/")[1] == term:
            raw.setdefault(item.group, item)
    targets = {k: i for k, i in ext.read_external("info1", root / "external").items() if k in raw}
    if len(raw) != 40 or raw.keys() != targets.keys():
        raise ValueError("Unexpected author set")
    data = _cached({i.member for i in [*raw.values(), *targets.values()]}, term, root)

    def view(item):
        rows, names = data[item.member]
        return item.book, {(s, a): v for s, a, v in rows}, dict(names)

    return {k: view(i) for k, i in raw.items()}, {k: view(i) for k, i in targets.items()}, targets
