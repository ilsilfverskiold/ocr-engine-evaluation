"""Per-document KV rulings file: what is stored, and how the matcher uses it.

Offline. Every test points the rulings folder at a temporary directory; the
judge call is replaced by a fixed reply, so nothing is paid and results/ is
never written.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluation.kv_value_judge as rulings
from evaluation import kv_value_groups as groups
from evaluation.ground_truth import GroundTruthLoader
from evaluation.shared_fields import reference_fields, reference_id, score_shared

ROOT = Path(__file__).resolve().parents[1]
INVOICE = ROOT / "documents/easy/invoice/invoice_000.png"
# Labels that no rule maps to "Seller" / "Client" / "Seller — IBAN".
OUTPUT = [("Seller Name", "Bradley-Andrade"), ("Client Name", "Castro PLC")]


def verdicts(gt, pairs, resolution):
    result = score_shared(gt, pairs, "key_value", resolution.synonyms, resolution.groups)
    return {v.path: v for v in result.verdicts}


class RulingsTest(unittest.TestCase):
    def setUp(self):
        self.gt = GroundTruthLoader().load(INVOICE)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = patch.object(rulings, "CACHE_ROOT", Path(self.tmp.name))
        self.root.start()
        os.environ.pop("GOOGLE_API_KEY", None)

    def tearDown(self):
        self.root.stop()
        self.tmp.cleanup()

    def judge(self, pairs, reply_for):
        """Run resolve once with a fake judge; reply_for(item) -> output_ids, synonym."""
        def ask(request):
            reply = {str(i["id"]): dict(zip(("output_ids", "synonym"), reply_for(i)), reason="test")
                     for i in request["review_items"]}
            return rulings.validate(request, reply), 0.0
        with patch.object(rulings, "_ask", ask), patch.dict(os.environ, {"GOOGLE_API_KEY": "test"}):
            return groups.resolve(self.gt, pairs, engine="engine_a")

    def stored(self):
        return json.loads(rulings._path(self.gt).read_text())

    def test_unknown_label_is_pending_without_a_ruling(self):
        res = groups.resolve(self.gt, OUTPUT, use_judge=False)
        self.assertIn("Seller", res.pending)
        self.assertEqual(verdicts(self.gt, OUTPUT, res)["Seller"].verdict, "missing")

    def test_accepted_and_rejected_rulings_are_filed_under_their_field(self):
        accept_seller = lambda item: ([1], True) if item["reference_key"] == "Seller" else ([], False)
        self.judge(OUTPUT, accept_seller)
        fields = self.stored()["fields"]
        seller, client = fields["Seller"], fields["Client"]
        self.assertEqual(seller["expected"], "Bradley-Andrade")
        self.assertEqual(seller["synonyms"][0]["key"], "Seller Name")
        accepted = seller["output_rulings"][0]
        self.assertEqual((accepted["verdict"], accepted["engine"]), ("accepted", "engine_a"))
        self.assertEqual(accepted["looked_at"], [{"output_id": 1, "key": "Seller Name", "value": "Bradley-Andrade"}])
        rejected = client["output_rulings"][0]
        self.assertEqual(rejected["verdict"], "rejected")
        self.assertEqual(rejected["looked_at"], [{"output_id": 2, "key": "Client Name", "value": "Castro PLC"}])

    def test_stored_rulings_are_reused_without_asking_again(self):
        self.judge(OUTPUT, lambda item: ([1], True) if item["reference_key"] == "Seller" else ([], False))
        res = groups.resolve(self.gt, OUTPUT, use_judge=False)
        self.assertEqual(res.pending, [])  # the rejection settles Client too
        got = verdicts(self.gt, OUTPUT, res)
        self.assertEqual(got["Seller"].verdict, "correct")
        self.assertEqual(got["Client"].verdict, "missing")

    def test_synonym_reaches_another_engine_output(self):
        self.judge(OUTPUT, lambda item: ([1], True) if item["reference_key"] == "Seller" else ([], False))
        other = [("Invoice no", "97159829"), ("Seller Name", "Bradley-Andrade")]
        res = groups.resolve(self.gt, other, use_judge=False)
        got = verdicts(self.gt, other, res)["Seller"]
        self.assertEqual((got.verdict, got.how), ("correct", "cached judge-confirmed KV mapping"))

    def test_output_ruling_is_not_applied_to_a_different_output(self):
        # Accepted without the synonym flag: only a ruling about OUTPUT exists.
        self.judge(OUTPUT, lambda item: ([1], False) if item["reference_key"] == "Seller" else ([], False))
        other = [("Seller Name", "Bradley-Andrade"), ("Notes", "x")]
        self.assertEqual(groups.resolve(self.gt, OUTPUT, use_judge=False).pending, [])
        self.assertIn("Seller", groups.resolve(self.gt, other, use_judge=False).pending)

    def test_one_output_never_fills_two_fields(self):
        # Two reference fields could both claim output 1; the judge picks it for both.
        self.judge(OUTPUT, lambda item: ([1], False) if item["reference_key"] in ("Seller", "Client") else ([], False))
        res = groups.resolve(self.gt, OUTPUT, use_judge=False)
        used = [i for g in res.groups for i in g["indices"]]
        self.assertEqual(len(used), len(set(used)))

    def test_label_repeated_on_the_page_is_never_a_synonym(self):
        record = rulings._read(self.gt)
        rulings.add_synonym(record, self.gt, "Item 1 — Net worth", "Net worth", "889,20", "r1")
        rulings.add_synonym(record, self.gt, "Seller — IBAN", "IBAN", "GB81LZWO32519172531418", "r2")
        rulings.add_synonym(record, self.gt, "Seller — IBAN", "IBAN", "GB81LZWO32519172531418", "r3")
        self.assertNotIn("Item 1 — Net worth", record["fields"])
        self.assertEqual(len(record["fields"]["Seller — IBAN"]["synonyms"]), 1)

    def test_conflicting_synonym_is_ignored_by_label(self):
        record = rulings._read(self.gt)
        rulings.add_synonym(record, self.gt, "Seller — IBAN", "Account", "GB81LZWO32519172531418", "r1")
        rulings.add_synonym(record, self.gt, "Date of issue", "Account", "09/18/2015", "r2")
        maps = rulings._cache_maps(record)
        self.assertNotIn("Account", maps)  # the label alone no longer decides
        self.assertEqual(maps[rulings.pair_identity("Account", "09/18/2015")], "Date of issue")

    def test_numeric_reference_inside_a_multi_number_value_is_ambiguous(self):
        # "2,00" sits inside a mashed row dump: which number answers Qty is
        # not established by containment, so it is no candidate and a single
        # selection of it never passes the coverage check.
        self.assertIsNone(groups.relation("2,00", "2,00 444,60 889,20", "Item 1 — Qty"))
        self.assertFalse(groups.complete_coverage("2,00", ["2,00 444,60 889,20"], "Item 1 — Qty"))
        # One number with words around it stays attributable.
        self.assertEqual(groups.relation("444,60", "USD 444,60", "Item 1 — Net price"),
                         "reference_inside_output")

    def test_accepted_ruling_failing_the_current_value_check_is_demoted(self):
        # A stored acceptance of a mashed multi-number value: the field stays
        # settled (no re-ask), but the credit falls with the tightened check.
        output = [("Row dump", "2,00 444,60 889,20"), ("Client Name", "Castro PLC")]
        record = rulings._read(self.gt)
        context_id = groups._context_id(self.gt, output)
        record["fields"]["Item 1 — Qty"] = {
            "expected": "2,00", "synonyms": [], "output_rulings": [{
                "engine": "engine_a", "output": context_id, "verdict": "accepted",
                "looked_at": [{"output_id": 1, "key": "Row dump", "value": "2,00 444,60 889,20"}],
                "reason": "legacy containment acceptance", "request_id": "r0"}]}
        rulings._save(self.gt, record)
        res = groups.resolve(self.gt, output, use_judge=False)
        self.assertNotIn("Item 1 — Qty", res.pending)
        self.assertEqual(verdicts(self.gt, output, res)["Item 1 — Qty"].verdict, "missing")


class ContainerKeysTest(unittest.TestCase):
    """A key that tags swathes of one output is structure, not a printed label."""

    # A layout dump: the date is present, but only under the container key "text".
    DUMP = [("text", "Invoice no: 97159829"), ("text", "Date of issue:"), ("text", "09/18/2015"),
            ("text", "Seller:"), ("text", "Bradley-Andrade"), ("text", "9879 Elizabeth Common"),
            ("text", "Tax Id: 985-73-8194"), ("text", "IBAN: GB81LZWO32519172531418")]

    def setUp(self):
        self.gt = GroundTruthLoader().load(INVOICE)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = patch.object(rulings, "CACHE_ROOT", Path(self.tmp.name))
        self.root.start()
        os.environ.pop("GOOGLE_API_KEY", None)

    def tearDown(self):
        self.root.stop()
        self.tmp.cleanup()

    def test_repeated_keys_are_containers_unique_labels_are_not(self):
        from evaluation.kv_schema_code import container_keys
        self.assertEqual(container_keys(self.DUMP), {"text"})
        labeled = [("Invoice no", "97159829"), ("Date of issue", "09/18/2015"), ("Seller", "Bradley-Andrade")]
        self.assertEqual(container_keys(labeled), set())

    def test_native_position_context_exempts_repeated_column_headers(self):
        from evaluation.kv_schema_code import container_keys, pair_eligible
        cells = [("Current Period", str(i)) for i in range(10)]
        context = [{"table": 0, "row": i, "column": 1} for i in range(10)]
        self.assertEqual(container_keys(cells, context), set())
        self.assertTrue(pair_eligible(0, cells, container_keys(cells, context), context))

    def test_container_pair_is_never_nominated_to_the_judge(self):
        asked = []
        with patch.object(rulings, "_ask", lambda req: asked.append(req) or ({}, 0.0)), \
             patch.dict(os.environ, {"GOOGLE_API_KEY": "test"}):
            res = groups.resolve(self.gt, self.DUMP, engine="engine_a")
        self.assertEqual(asked, [])
        self.assertEqual(res.pending, [])
        self.assertEqual(verdicts(self.gt, self.DUMP, res)["Date of issue"].verdict, "missing")

    def test_stored_ruling_over_container_pairs_is_inert(self):
        record = rulings._read(self.gt)
        context_id = groups._context_id(self.gt, self.DUMP)
        record["fields"]["Date of issue"] = {
            "expected": "09/18/2015", "synonyms": [], "output_rulings": [{
                "engine": "engine_a", "output": context_id, "verdict": "accepted",
                "looked_at": [{"output_id": 3, "key": "text", "value": "09/18/2015"}],
                "reason": "legacy value-based mapping", "request_id": "r0"}]}
        rulings._save(self.gt, record)
        res = groups.resolve(self.gt, self.DUMP, use_judge=False)
        self.assertEqual(res.pending, [])
        got = verdicts(self.gt, self.DUMP, res)["Date of issue"]
        self.assertEqual(got.verdict, "missing")

    def test_labeled_pair_still_matches_beside_a_container_dump(self):
        mixed = self.DUMP + [("Invoice no", "97159829")]
        res = groups.resolve(self.gt, mixed, use_judge=False)
        got = verdicts(self.gt, mixed, res)["Invoice no"]
        self.assertEqual((got.verdict, got.value), ("correct", "97159829"))

    def test_reference_segment_exempts_a_repeated_section_label(self):
        from evaluation.kv_schema_code import container_keys
        repeated = [("Sender / Reference Number", str(i)) for i in range(10)]
        self.assertEqual(container_keys(repeated), {"sender reference number"})
        self.assertEqual(container_keys(repeated, reference_labels={"sender reference number"}), set())

    def test_exemption_never_covers_format_keys(self):
        from evaluation.kv_schema_code import container_keys
        from evaluation.shared_fields import reference_label_segments
        labels = reference_label_segments(self.gt, "key_value")
        self.assertNotIn("text", labels)
        self.assertEqual(container_keys(self.DUMP, reference_labels=labels), {"text"})

    def test_unsettling_ruling_stops_instead_of_replaying(self):
        # The judge (via the identifier recompute) accepts a container pair the
        # eligibility filter then drops: without a guard the same request would
        # replay its stored answer forever.
        dump = self.DUMP + [("Bank code", "GB81LZWO32519172531418")]
        asked = []

        def ask(request):
            asked.append(request["id"])
            container_id = next(i + 1 for i, (k, v) in enumerate(dump)
                                if k == "text" and "IBAN" in str(v))
            reply = {str(i["id"]): {"output_ids": [container_id], "synonym": False, "reason": "test"}
                     for i in request["review_items"]}
            return rulings.validate(request, reply), 0.0

        with patch.object(rulings, "_ask", ask), patch.dict(os.environ, {"GOOGLE_API_KEY": "test"}):
            res = groups.resolve(self.gt, dump, engine="engine_a")
        self.assertEqual(len(asked), len(set(asked)), "a request was re-asked")
        self.assertTrue(res.errors or not res.pending or
                        verdicts(self.gt, dump, res)["Seller — IBAN"].verdict != "correct")
        self.assertNotEqual(verdicts(self.gt, dump, res)["Seller — IBAN"].verdict, "correct")


class BlankCandidateTest(unittest.TestCase):
    """An expected blank is attributable only to a pair whose key names the
    field; any other blank value in the output is noise, not a candidate."""

    TAX = ROOT / "documents/medium/tax_form/tax_003.png"

    def setUp(self):
        self.gt = GroundTruthLoader().load(self.TAX)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = patch.object(rulings, "CACHE_ROOT", Path(self.tmp.name))
        self.root.start()
        os.environ.pop("GOOGLE_API_KEY", None)

    def tearDown(self):
        self.root.stop()
        self.tmp.cleanup()

    def test_anonymous_blank_values_are_not_candidates(self):
        blank_fields = [f.path for f in reference_fields(self.gt) if f.value in (None, "")]
        self.assertTrue(blank_fields)
        output = [("Unrelated label", ""), ("Another line", "-")]
        res = groups.resolve(self.gt, output, use_judge=False)
        self.assertEqual([p for p in res.pending if p in blank_fields], [])

    def test_key_named_blank_is_still_reviewed(self):
        # "First name" names the four dependent-row fields without deciding
        # which row: still a judge item, unlike an anonymous blank.
        rows = [f.path for f in reference_fields(self.gt)
                if f.path.endswith("First name") and f.value in (None, "")]
        self.assertTrue(rows)
        output = [("First name", ""), ("Unrelated label", "")]
        res = groups.resolve(self.gt, output, use_judge=False)
        self.assertTrue(set(rows) & set(res.pending))


class CommittedRulingsTest(unittest.TestCase):
    def test_every_page_file_is_current_and_readable(self):
        loader = GroundTruthLoader()
        # Images are not in Git; the corpus manifest names each page's path.
        images = {Path(e["file"]).stem: ROOT / e["file"]
                  for e in json.loads((ROOT / "documents/manifest.json").read_text())}
        pages = sorted(rulings.CACHE_ROOT.glob("*.json"))
        self.assertEqual(len(pages), 65)
        for page in pages:
            gt = loader.load(images[page.stem])
            data = json.loads(page.read_text())
            self.assertEqual((data["version"], data["reference_id"]), (rulings.VERSION, reference_id(gt)), page.name)
            paths = {f.path: f.value for f in reference_fields(gt)}
            for path, field in data["fields"].items():
                self.assertEqual(field["expected"], paths[path], (page.name, path))
                for ruling in field.get("output_rulings", []):
                    self.assertIn(ruling["verdict"], ("accepted", "rejected"))
                    self.assertTrue(ruling["looked_at"], (page.name, path))
                    self.assertTrue(all({"output_id", "key", "value"} <= set(p) for p in ruling["looked_at"]))


if __name__ == "__main__":
    unittest.main()
