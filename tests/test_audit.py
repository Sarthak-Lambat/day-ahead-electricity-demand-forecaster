import csv
import tempfile
import unittest
from pathlib import Path

from src.audit import audit_directory, parse_timestamp


class AuditTests(unittest.TestCase):
    def test_parse_timestamp_rejects_naive_values(self):
        with self.assertRaises(ValueError):
            parse_timestamp("2018-01-01 00:00:00")

    def test_audit_detects_duplicate_weather_keys_and_missing_target(self):
        energy_header = ["time", "total load actual"]
        energy_rows = [
            ["2018-01-01 00:00:00+01:00", "100"],
            ["2018-01-01 01:00:00+01:00", ""],
        ]
        weather_header = [
            "dt_iso", "city_name", "temp", "temp_min", "temp_max", "pressure",
            "humidity", "wind_speed", "wind_deg", "rain_1h", "rain_3h",
            "snow_3h", "clouds_all", "weather_id", "weather_main",
            "weather_description", "weather_icon",
        ]
        weather_row = [
            "2018-01-01 00:00:00+01:00", " Madrid", "280", "280", "280",
            "1000", "50", "1", "0", "0", "0", "0", "20", "800",
            "clear", "sky is clear", "01d",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "data" / "raw"
            raw.mkdir(parents=True)
            with (raw / "energy_dataset.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(energy_header)
                writer.writerows(energy_rows)
            with (raw / "weather_features.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(weather_header)
                writer.writerow(weather_row)
                writer.writerow(weather_row)

            result = audit_directory(raw)

        self.assertEqual(result["energy"]["rows"], 2)
        self.assertEqual(len(result["energy"]["target_missing_timestamps"]), 1)
        madrid = result["weather"]["city_summaries"]["Madrid"]
        self.assertEqual(madrid["duplicate_key_groups"], 1)
        self.assertEqual(madrid["duplicate_extra_rows"], 1)


if __name__ == "__main__":
    unittest.main()
