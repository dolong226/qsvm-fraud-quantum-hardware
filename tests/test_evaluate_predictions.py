"""Hand-computed metric checks; fixtures are not model results."""

import csv
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_predictions import Prediction, evaluate, read_predictions


def predictions(labels, scores):
    return [Prediction(str(i), label, score) for i, (label, score) in enumerate(zip(labels, scores))]


class EvaluationTests(unittest.TestCase):
    def test_hand_computed_confusion_and_ap(self):
        rows = predictions([0, 1, 0, 1, 0, 0], [6, 5, 4, 3, 2, 1])
        result = evaluate(rows, 2)
        self.assertEqual([result[k] for k in ("tp", "fp", "fn", "tn")], [1, 1, 1, 3])
        self.assertEqual(result["average_precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["false_positive_rate"], 0.25)

    def test_ap_groups_ties_and_selection_ignores_file_order(self):
        rows = predictions([1, 0, 1, 0], [0.9, 0.9, 0.1, 0.1])
        expected = evaluate(rows, 1)
        self.assertTrue(expected["boundary_has_equal_scores"])
        self.assertEqual(expected["average_precision"], 0.5)
        for order in permutations(rows):
            self.assertEqual(evaluate(list(order), 1), expected)

    def test_tie_selection_does_not_consult_labels(self):
        rows = predictions([1, 0, 0, 0], [1, 1, 1, 1])
        inverted = [Prediction(row.record_id, 1 - row.y_true, row.y_score) for row in rows]
        self.assertEqual(evaluate(rows, 2)["selected_record_ids"],
                         evaluate(inverted, 2)["selected_record_ids"])

    def test_rare_fraud_denominators(self):
        rows = predictions([1] + [0] * 99, list(range(100, 0, -1)))
        result = evaluate(rows, 2)
        self.assertEqual(result["fraud_rate"], 0.01)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["false_positive_rate"], 1 / 99)

    def test_missing_classes_and_zero_budget(self):
        negative = evaluate(predictions([0, 0], [2, 1]), 0)
        self.assertIsNone(negative["average_precision"])
        self.assertIsNone(negative["recall"])
        self.assertIsNone(negative["precision"])
        positive = evaluate(predictions([1, 1], [2, 1]), 2)
        self.assertEqual(positive["average_precision"], 1)
        self.assertIsNone(positive["false_positive_rate"])
        self.assertEqual(evaluate(predictions([1, 0], [2, 1]), 0)["recall"], 0)

    def test_invalid_data_and_budgets_fail(self):
        cases = [[], [Prediction("", 0, 1)], [Prediction("a", 2, 1)],
                 [Prediction("a", 0, float("nan"))], [Prediction("a", 0, float("inf"))],
                 [Prediction("a", 0, 1), Prediction("a", 1, 2)]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(rows, 0)
        for budget in (-1, 3, 1.5, True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                evaluate(predictions([0, 1], [2, 1]), budget)

    def test_csv_cli_and_json_export(self):
        temporary_root = (ROOT / "tests").resolve()
        temporary_root.relative_to(ROOT.resolve())
        with tempfile.TemporaryDirectory(dir=temporary_root, prefix="metric-check-") as directory:
            Path(directory).resolve().relative_to(temporary_root)
            source = Path(directory) / "fixture.csv"
            output = Path(directory) / "reports" / "fixture.json"
            with source.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows([("record_id", "y_true", "y_score"),
                                  ("a", "1", "-0.2"), ("b", "0", "-0.8")])
            self.assertEqual(len(read_predictions(source)), 2)
            command = [sys.executable, str(ROOT / "scripts" / "evaluate_predictions.py"),
                       str(source), "--max-alerts", "1", "--output", str(output)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text(encoding="utf-8")))
            self.assertEqual(report["tp"], 1)
            self.assertEqual(report["selected_record_ids"], ["a"])
            source.write_text("record_id,y_true,y_score\na,1,NaN\n", encoding="utf-8")
            invalid = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)


if __name__ == "__main__":
    unittest.main()
