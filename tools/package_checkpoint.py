"""Export a local Excel checkpoint without the author's name or local save location."""

import argparse
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from cellf import engine, pipeline


def package(source, model, dest):
    net, _, _ = pipeline.load_auditor(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as src, ZipFile(dest, "x") as out:
        for entry in src.infolist():
            data = src.read(entry)
            if entry.filename == "xl/workbook.xml":
                data = re.sub(
                    rb"<mc:AlternateContent[^>]*><mc:Choice[^>]*><x15ac:absPath[^>]*/>"
                    rb"</mc:Choice></mc:AlternateContent>",
                    b"",
                    data,
                )
                if b"absPath" in data:
                    raise ValueError("Unexpected save location metadata")
            elif entry.filename == "docProps/core.xml":
                data = re.sub(rb"<cp:lastModifiedBy>[^<]*</cp:lastModifiedBy>", b"", data)
                data = re.sub(rb"<dc:creator>[^<]*</dc:creator>", b"", data)
            out.writestr(entry, data)
    with ZipFile(source) as src, ZipFile(dest) as out:
        for name in src.namelist():
            if name not in ("docProps/core.xml", "xl/workbook.xml") and src.read(name) != out.read(
                name
            ):
                raise ValueError(f"Changed workbook part {name}")
    stored, _, _ = engine._read_excel(dest, net.w.shape[1] - 1, len(net.w), 32, 1)
    np.testing.assert_array_equal(net.w, stored.w)
    np.testing.assert_array_equal(net.v, stored.v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    package(args.source, args.model, args.dest)
