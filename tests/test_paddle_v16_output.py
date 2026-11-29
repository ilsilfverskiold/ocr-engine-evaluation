import unittest
import io
from types import SimpleNamespace
from PIL import Image

from modal_apps.paddleocr_vl_1_6_app import PaddleOCRVL16Inference


class PaddleV16OutputTest(unittest.TestCase):
    def test_mixed_conversion_and_spotting_batch_keeps_input_order(self):
        payload = io.BytesIO()
        Image.new("RGB", (10, 20), "white").save(payload, format="PNG")
        calls = []
        def predict(paths, **kwargs):
            calls.append(kwargs)
            return paths
        adapter = SimpleNamespace(
            _pipeline=SimpleNamespace(predict=predict),
            _result_to_response=lambda res, size, spotting=False: {"raw_text": str(spotting)},
            _take_startup_metadata=lambda: (0, False),
            _error_response=lambda error, doc: {"error": str(error), "document_path": doc})
        items = [{"bytes": payload.getvalue(), "document_path": name, "prompt": prompt}
                 for name, prompt in (("spot", "Spotting:"), ("doc", None), ("bad", "extract JSON"))]
        output = PaddleOCRVL16Inference._run_batch(adapter, items)
        self.assertEqual([x["document_path"] for x in output["results"]], ["spot", "doc", "bad"])
        self.assertEqual([x.get("raw_text") for x in output["results"]], ["True", "False", None])
        self.assertEqual([c["use_layout_detection"] for c in calls], [True, False])
        self.assertEqual([c["prompt_label"] for c in calls], [None, "spotting"])
        self.assertTrue(all(c["use_queues"] for c in calls))
        self.assertIn("no response_format", output["results"][2]["error"])
        def fail_spotting(paths, **kwargs):
            if kwargs["prompt_label"] == "spotting":
                raise RuntimeError("spotting failed after conversion completed")
            return paths
        adapter._pipeline.predict = fail_spotting
        failed = PaddleOCRVL16Inference._run_batch(adapter, items)
        self.assertEqual(failed["results"][1]["raw_text"], "False")
        self.assertIn("spotting failed", failed["results"][0]["error"])
        self.assertIn("no response_format", failed["results"][2]["error"])

    def test_header_and_table_from_same_result(self):
        page = {
            "width": 100, "height": 100,
            "parsing_res_list": [
                {"block_label": "header", "block_content": "Invoice no: 26343874",
                 "block_bbox": [0, 0, 100, 20], "block_order": 0},
                {"block_label": "table", "block_content":
                 "<table><tr><td>Item</td><td>9</td></tr></table>",
                 "block_bbox": [0, 20, 100, 80], "block_order": 1},
            ],
        }
        result = SimpleNamespace(markdown={"markdown_texts": "<table><tr><td>Item</td>"
                                                  "<td>9</td></tr></table>"},
                                 json={"res": page})
        adapter = SimpleNamespace(_dig=PaddleOCRVL16Inference._dig,
                                  _model_version=lambda: "test", _layout_info="test",
                                  _versions={})
        output = PaddleOCRVL16Inference._result_to_response(adapter, result, (100, 100))
        self.assertIn("Invoice no: 26343874", output["raw_text"])
        self.assertIn("Invoice no: 26343874", output["structured_output"]["markdown"])
        self.assertNotIn("<table", output["raw_text"])
        self.assertEqual(output["structured_output"]["pipeline_config"]
                         ["markdown_ignore_labels"], [])


if __name__ == "__main__":
    unittest.main()
