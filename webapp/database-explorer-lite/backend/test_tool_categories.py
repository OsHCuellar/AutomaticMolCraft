import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tool_runtime


class TestToolCategories(unittest.TestCase):
    def test_category_is_optional_and_exposed_to_frontend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tool_id, category in [("sample_one", "Research Methods"), ("sample_two", None)]:
                directory = root / tool_id
                directory.mkdir()
                (directory / "runner.py").write_text("def run_tool(dataset, params): return {}\n")
                manifest = {"id": tool_id, "name": tool_id, "inputs": []}
                if category is not None:
                    manifest["category"] = category
                (directory / "manifest.json").write_text(json.dumps(manifest))
            with patch.dict("os.environ", {"MOLCRAFT_TOOLS_DIR": str(root)}):
                tools, errors = tool_runtime.discover_tools()
            self.assertEqual(errors, [])
            by_id = {tool.id: tool.to_public_dict() for tool in tools}
            self.assertEqual(by_id["sample_one"]["category"], "Research Methods")
            self.assertEqual(by_id["sample_two"]["category"], "Other Tools")

    def test_invalid_categories_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "runner.py").write_text("def run_tool(dataset, params): return {}\n")
            for invalid in ["", "   ", 42, [], {}]:
                path = directory / "manifest.json"
                with self.subTest(category=invalid):
                    with self.assertRaises(tool_runtime.ToolError):
                        tool_runtime._validate_manifest(path, {"id": "sample", "name": "Sample", "inputs": [], "category": invalid})
