"""Tests validating final_notebook.ipynb JSON structure, 5-role order, and zero secrets."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "final_notebook.ipynb"

SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"gho_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
)


class TestFinalNotebook(unittest.TestCase):
    """Validate Colab notebook structure, cell sequencing, and secret hygiene."""

    def test_valid_nbformat_json_and_ast_parseable_code_cells(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists())
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIsInstance(nb.get("cells"), list)
        self.assertGreaterEqual(len(nb["cells"]), 12)
        self.assertEqual(nb["metadata"].get("accelerator"), "GPU")
        self.assertEqual(
            nb["metadata"].get("colab"), {"gpuType": "T4", "provenance": []}
        )

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 11)

        for idx, cell in enumerate(nb["cells"]):
            self.assertIn(cell.get("cell_type"), ("markdown", "code"))
            src = "".join(cell.get("source", []))
            self.assertTrue(src.strip(), f"Cell {idx} has empty source")
            if cell["cell_type"] == "code":
                self.assertIn("outputs", cell)
                self.assertIn("execution_count", cell)
                # Every code cell must be valid Python AST (no shell ! or % magics)
                ast.parse(src)

    def test_complete_five_role_sequence_and_four_role1_cells(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        code_sources = [
            "".join(c["source"])
            for c in nb["cells"]
            if c.get("cell_type") == "code"
        ]

        joined = "\n".join(code_sources)
        # Setup & sync checks
        self.assertIn("drive.mount", joined)
        self.assertIn('userdata.get("GITHUB_TOKEN")', joined)
        self.assertIn("GIT_TERMINAL_PROMPT", joined)
        self.assertIn("http.https://github.com/.extraheader", joined)
        self.assertIn("getpass.getpass", joined)
        self.assertIn("kagglehub", joined)
        self.assertIn('SMOKE_TEST = True  #@param {type:"boolean"}', joined)
        self.assertIn('FORCE_RETRAIN = False  #@param {type:"boolean"}', joined)
        self.assertIsNotNone(re.search(r"[\u0600-\u06FF]", joined))
        # Must NOT blindly reinstall pre-installed Colab libraries
        self.assertNotIn("pip install torch", joined)
        self.assertNotIn("requirements.txt", joined)

        # Verify exact ordered milestones across code cells
        markers = [
            "drive.mount",                  # Setup & sync
            "SMOKE_TEST =",                 # Config toggles
            "# Cell 1.1:",                  # Role 1.1 download
            "# Cell 1.2:",                  # Role 1.2 clean & EDA
            "# Cell 1.3:",                  # Role 1.3 splits.csv
            "# Cell 1.4:",                  # Role 1.4 DataLoaders
            "BrainTumorNN",                 # Role 2
            "BrainTumorCNN",                # Role 3
            "BrainTumorResNet18",           # Role 4
            "evaluate_models",              # Role 5 metrics
            "comparison_curves.png",        # Role 5 plots & discussion
        ]
        matched_indices: list[int] = []
        cursor = 0
        for marker in markers:
            found_at = None
            for i in range(cursor, len(code_sources)):
                if marker in code_sources[i]:
                    found_at = i
                    cursor = i + 1
                    break
            self.assertIsNotNone(
                found_at, f"Missing or out-of-order notebook marker: {marker}"
            )
            matched_indices.append(found_at)

        self.assertEqual(matched_indices, sorted(matched_indices))
        self.assertEqual(len(set(matched_indices)), len(markers))

    def test_zero_hardcoded_secrets_across_repository(self) -> None:
        files_to_scan = [NOTEBOOK_PATH] + list((REPO_ROOT / "src").rglob("*.py"))
        for path in files_to_scan:
            text = path.read_text(encoding="utf-8")
            for pattern in SECRET_PATTERNS:
                self.assertIsNone(
                    pattern.search(text),
                    f"Potential hardcoded secret detected in {path}",
                )


if __name__ == "__main__":
    unittest.main()
