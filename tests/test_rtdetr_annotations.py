"""Check that RT-DETR's dense labels preserve shared annotation semantics."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools.prepare_rtdetr_annotations import prepare


class RTDETRAnnotationsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name) / "val.json"
        self.destination = self.source.parent / "rtdetr" / "val.json"
        self.doc = {
            "images": [{"id": 7, "file_name": "val/images/example.jpg",
                        "width": 640, "height": 480}],
            "categories": [{"id": 1, "name": "first"},
                           {"id": 2, "name": "last"}],
            "annotations": [{"id": 3, "image_id": 7, "category_id": 2,
                             "bbox": [10, 20, 30, 40], "area": 1200,
                             "iscrowd": 0}],
        }

    def convert(self):
        self.source.write_text(json.dumps(self.doc), encoding="utf-8")
        prepare(self.source, self.destination)

    def test_roundtrip_preserves_every_field_and_shared_source(self):
        original = copy.deepcopy(self.doc)
        self.convert()
        converted = json.loads(self.destination.read_text(encoding="utf-8"))
        self.assertEqual(converted["annotations"][0]["category_id"], 1)
        for category in converted["categories"]:
            category["id"] += 1
        for annotation in converted["annotations"]:
            annotation["category_id"] += 1
        self.assertEqual(converted, original)
        self.assertEqual(json.loads(self.source.read_text(encoding="utf-8")), original)

    def test_rejects_non_dense_categories(self):
        self.doc["categories"][-1]["id"] = 45
        with self.assertRaisesRegex(ValueError, "dense category ids"):
            self.convert()
        self.assertFalse(self.destination.exists())

    def test_rejects_annotation_with_unknown_category(self):
        self.doc["annotations"][0]["category_id"] = 45
        with self.assertRaisesRegex(ValueError, "unknown category"):
            self.convert()
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
