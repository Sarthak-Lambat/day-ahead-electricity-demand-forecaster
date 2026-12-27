import unittest

from src.time_rules import assert_features_known_at_cutoff, forecast_cutoff


class CutoffRuleTests(unittest.TestCase):
    def test_cutoff_is_local_noon_and_handles_dst(self):
        target = "2018-10-28 00:00:00+02:00"
        self.assertEqual(forecast_cutoff(target).isoformat(), "2018-10-27T12:00:00+02:00")

    def test_future_feature_is_rejected(self):
        target = "2018-10-28 00:00:00+02:00"
        safe = ["2018-10-27 11:00:00+02:00"]
        assert_features_known_at_cutoff(target, safe)
        with self.assertRaises(ValueError):
            assert_features_known_at_cutoff(target, ["2018-10-27 13:00:00+02:00"])

