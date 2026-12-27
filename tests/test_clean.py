import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.clean import build_database, clean_pressure_hpa, deduplicate_weather


class CleaningTests(unittest.TestCase):
    def test_pressure_scale_normalization_and_invalid_value(self):
        self.assertAlmostEqual(clean_pressure_hpa("102153"), 1021.53)
        self.assertAlmostEqual(clean_pressure_hpa("1008371"), 1008.371)
        self.assertIsNone(clean_pressure_hpa("0"))

    def test_weather_deduplication_uses_city_and_utc_key(self):
        row = {
            "dt_iso": "2018-01-01 00:00:00+01:00", "city_name": " Barcelona",
            "temp": "280", "temp_min": "280", "temp_max": "280", "pressure": "1000",
            "humidity": "50", "wind_speed": "1", "wind_deg": "0", "rain_1h": "0",
            "rain_3h": "0", "snow_3h": "0", "clouds_all": "20", "weather_id": "800",
            "weather_main": "clear", "weather_description": "sky", "weather_icon": "01n",
        }
        rows = deduplicate_weather([row, dict(row, temp="282")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["city_name"], "Barcelona")
        self.assertAlmostEqual(rows[0]["temp"], 7.85, places=2)

    def test_build_database_has_one_model_row_per_energy_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            with (raw / "energy_dataset.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["time", "total load actual", "total load forecast"])
                writer.writerow(["2018-01-01 00:00:00+01:00", "100", "99"])
            with (raw / "weather_features.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["dt_iso", "city_name", "temp", "temp_min", "temp_max", "pressure", "humidity", "wind_speed", "wind_deg", "rain_1h", "rain_3h", "snow_3h", "clouds_all", "weather_id", "weather_main", "weather_description", "weather_icon"])
                writer.writerow(["2018-01-01 00:00:00+01:00", " Madrid", "273.15", "273.15", "273.15", "1000", "50", "1", "0", "0", "0", "0", "20", "800", "clear", "sky", "01n"])
            output = root / "db.sqlite"
            summary = build_database(raw, output)
            with sqlite3.connect(output) as connection:
                count = connection.execute("SELECT COUNT(*) FROM modeling_table").fetchone()[0]
                weather = connection.execute("SELECT weather_city_count FROM modeling_table").fetchone()[0]
            self.assertEqual(summary["modeling_rows"], 1)
            self.assertEqual(count, 1)
            self.assertEqual(weather, 1)


if __name__ == "__main__":
    unittest.main()

