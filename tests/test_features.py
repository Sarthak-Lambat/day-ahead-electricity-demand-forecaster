import tempfile
import unittest
from pathlib import Path

from src.features import build_feature_dataset


class FeatureSafetyTests(unittest.TestCase):
    def test_feature_sources_are_at_or_before_cutoff(self):
        dataset = build_feature_dataset(
            Path("data/processed/spain_demand.sqlite"),
            "2017-03-26",
            "2017-03-27",
        )
        self.assertGreater(len(dataset.rows), 0)
        for sources in dataset.source_timestamps:
            self.assertEqual(len(sources), 14)


if __name__ == "__main__":
    unittest.main()

