"""List the key-value reference fields that are cells of the page's gold table.

Writes documents/structured_references/kv_table_fields.json. The viewer reads it for the key-value
"Outside tables" column: the same stored field verdicts as the score, counted only over fields that are
not table cells, so the Tables leg's cells are not counted a second time. Nothing is scored here.

A reference field is a table cell when a body cell of the page's gold table (documents/table_references/
gold/, read with the Tables leg's own parser) holds its value, compared as lowercase letters and digits or as
the same number, and the cell's column header or row label is one part of the field name ("Account Overview
— Beginning of Period Value — Current Period" sits under "Current Period" in the row "Beginning of Period
Value"). A blank field needs a blank cell with both its header and its row label in the name. A field that
shares its row with a table cell ("Shipment 6 — Date") and ends in a column header is a cell of that row too.

    python scripts/kv_table_fields.py           # rewrite the file
    python scripts/kv_table_fields.py --check   # exit 1 when the file is out of date
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.table_cells import parse_tables  # noqa: E402

STRUCTURED = ROOT / "documents/structured_references/gold"
TABLES = ROOT / "documents/table_references/gold"
OUT = ROOT / "documents/structured_references/kv_table_fields.json"
SEP = " — "


def norm(value) -> str:
    return re.sub(r"[^0-9a-z]+", "", "" if value is None else str(value).lower())


def number(value):
    text = re.sub(r"[^0-9.\-]", "", "" if value is None else str(value).replace(",", ""))
    try:
        return float(text) if re.search(r"[0-9]", text) else None
    except ValueError:
        return None


def body_cells(markup: str) -> list[dict]:
    """Each body cell with the headers above it and its row's first cell, as the Tables leg parses them."""
    out = []
    for table in parse_tables(markup):
        depth = max((c.rowspan for c in table.cells if c.row == 0), default=1)
        heads = [c for c in table.cells if c.row < depth]
        for cell in table.cells:
            if cell.row < depth:
                continue
            row = sorted((c for c in table.cells if c.row == cell.row), key=lambda c: c.col)
            span = range(cell.col, cell.col + cell.colspan)
            out.append({"text": cell.text, "col": cell.col,
                        "heads": [h.text for h in heads if any(h.col <= j < h.col + h.colspan for j in span)],
                        "row": row[0].text if row and row[0] is not cell else ""})
    return out


def table_fields(fields: dict, cells: list[dict]) -> list[str]:
    found = set()
    for path, value in fields.items():
        parts = {norm(p) for p in path.split(SEP)}
        blank = not norm(value)
        for c in cells:
            head = any(norm(h) in parts for h in c["heads"])
            row = bool(norm(c["row"])) and norm(c["row"]) in parts
            if blank:
                hit = not norm(c["text"]) and head and row
            else:
                same = norm(c["text"]) == norm(value) or (number(c["text"]) is not None and number(c["text"]) == number(value))
                hit = same and (head or row)
            if hit:
                found.add(path)
                break
    headers = {norm(h) for c in cells for h in c["heads"] if norm(h)}
    rows = {p.rsplit(SEP, 1)[0] for p in found if SEP in p}
    for path in fields:
        if path not in found and SEP in path:
            prefix, last = path.rsplit(SEP, 1)
            if prefix in rows and norm(last) in headers:
                found.add(path)
    return sorted(found)


def build() -> dict:
    pages = {}
    for f in sorted(STRUCTURED.glob("*.json")):
        ref = json.loads(f.read_text(encoding="utf-8"))
        tf = TABLES / f.name
        cells = body_cells(json.loads(tf.read_text(encoding="utf-8"))["table_html"]) if tf.exists() else []
        pages[ref["page"]] = {
            "structured_reference_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            "table_reference_sha256": hashlib.sha256(tf.read_bytes()).hexdigest() if tf.exists() else None,
            "table_fields": table_fields(ref.get("true_json") or {}, cells),
        }
    return {"_about": "Key-value reference fields that are cells of the page's gold table; written by "
                      "scripts/kv_table_fields.py, read by the viewer's key-value Outside tables column. "
                      "Not used in scoring.",
            "pages": pages}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="exit 1 when the saved file differs from a fresh build")
    a = p.parse_args()
    text = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if a.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("up to date" if same else f"{OUT.relative_to(ROOT)} is out of date: run scripts/kv_table_fields.py")
        sys.exit(0 if same else 1)
    OUT.write_text(text, encoding="utf-8")
    data = json.loads(text)["pages"]
    print(f"wrote {OUT.relative_to(ROOT)}: {sum(len(v['table_fields']) for v in data.values())} table-cell fields on "
          f"{sum(bool(v['table_fields']) for v in data.values())} of {len(data)} pages")


if __name__ == "__main__":
    main()
