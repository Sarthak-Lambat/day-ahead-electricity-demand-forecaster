import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.baselines import previous_week_timestamp_utc
from src.time_rules import assert_features_known_at_cutoff


class BaselineTests(unittest.TestCase):
    def test_previous_week_matches_local_wall_clock_across_dst(self):
        before_fallback = previous_week_timestamp_utc("2018-10-28 02:00:00+02:00")
        after_fallback = previous_week_timestamp_utc("2018-10-28 02:00:00+01:00")
        self.assertEqual(before_fallback.isoformat(), "2018-10-21T00:00:00+00:00")
        self.assertEqual(after_fallback.isoformat(), "2018-10-21T00:00:00+00:00")

    def test_weekly_source_is_before_forecast_cutoff(self):
        target = "2018-03-26 13:00:00+02:00"
        source = previous_week_timestamp_utc(target).isoformat()
        assert_features_known_at_cutoff(target, [source])


if __name__ == "__main__":
    unittest.main()

