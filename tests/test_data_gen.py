import json
import unittest
from pathlib import Path

from src.matcher.data_gen import generate_dataset


class DataGeneratorTests(unittest.TestCase):
    def test_same_seed_generates_identical_data(self):
        run1 = generate_dataset(seed=42)
        run2 = generate_dataset(seed=42)
        self.assertEqual(run1, run2)

        for name in run1:
            text1 = "".join(
                json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                for row in run1[name]
            )
            text2 = "".join(
                json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                for row in run2[name]
            )
            self.assertEqual(text1.encode("utf-8"), text2.encode("utf-8"))

    def test_dataset_has_required_record_counts(self):
        dataset = generate_dataset(seed=42)
        self.assertEqual(len(dataset["candidates"]), 300)
        self.assertEqual(len(dataset["jobs"]), 60)
        self.assertEqual(len(dataset["outcomes"]), 1200)


if __name__ == "__main__":
    unittest.main()
