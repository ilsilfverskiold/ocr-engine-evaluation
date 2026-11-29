"""scripts/kv_table_fields.py: the committed table-cell list is current and splits fields as documented."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kv_table_fields", ROOT / "scripts/kv_table_fields.py")
ktf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ktf)


def test_committed_list_matches_a_fresh_build():
    assert json.loads(ktf.OUT.read_text(encoding="utf-8")) == json.loads(json.dumps(ktf.build(), ensure_ascii=False))


def test_value_under_its_header_and_row_is_a_table_cell():
    cells = ktf.body_cells("<table><tr><th></th><th>Current Period</th></tr>"
                           "<tr><td>Beginning of Period Value</td><td>$637,990.00</td></tr></table>")
    fields = {"Account Overview — Beginning of Period Value — Current Period": "$637,990.00",
              "Invoice no": "637990"}
    assert ktf.table_fields(fields, cells) == ["Account Overview — Beginning of Period Value — Current Period"]


def test_blank_field_needs_header_and_row_and_siblings_follow_their_row():
    cells = ktf.body_cells("<table><tr><th>Shipment Number</th><th>Date</th><th>Weight</th></tr>"
                           "<tr><td>7725716318</td><td>01-27-1990</td><td></td></tr></table>")
    fields = {"Shipment 6 — Date": "01-27-1990", "Shipment 6 — Weight": None, "Weight": None}
    # The blank weight has no row label in its name, but its row ("Shipment 6") holds a table cell.
    assert ktf.table_fields(fields, cells) == ["Shipment 6 — Date", "Shipment 6 — Weight"]
