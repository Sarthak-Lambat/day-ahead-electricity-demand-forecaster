# %% [markdown]
# Phase 3 — Exploration
#
# This notebook-style file reads only the cleaned SQLite modeling table. It
# describes demand by local hour, weekday, season, and five-degree temperature
# bins. The calculations use non-missing actual load and weather observations.
# The temperature relationship is descriptive, not a causal estimate.

# %%
from __future__ import annotations

import csv
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean


DB_PATH = Path("data/processed/spain_demand.sqlite")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


with sqlite3.connect(DB_PATH) as connection:
    connection.row_factory = sqlite3.Row
    rows = [
        dict(row)
        for row in connection.execute(
            """
            SELECT local_hour, weekday, month, season,
                   weather_temp_c_mean, actual_load_mw
            FROM modeling_table
            WHERE actual_load_mw IS NOT NULL
              AND weather_temp_c_mean IS NOT NULL
            """
        ).fetchall()
    ]


def group_mean(key_function):
    grouped = defaultdict(list)
    for row in rows:
        grouped[key_function(row)].append(row["actual_load_mw"])
    return {
        key: {
            "observations": len(values),
            "mean_load_mw": mean(values),
            "min_load_mw": min(values),
            "max_load_mw": max(values),
        }
        for key, values in grouped.items()
    }


hourly = group_mean(lambda row: row["local_hour"])
weekday = group_mean(lambda row: row["weekday"])
season = group_mean(lambda row: row["season"])

temperature = defaultdict(list)
for row in rows:
    lower = math.floor(row["weather_temp_c_mean"] / 5) * 5
    temperature[lower].append(row["actual_load_mw"])
temperature_bins = {
    lower: {
        "upper_c": lower + 5,
        "observations": len(values),
        "mean_load_mw": mean(values),
        "min_load_mw": min(values),
        "max_load_mw": max(values),
    }
    for lower, values in temperature.items()
}


def write_csv(path: Path, fieldnames, records) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


write_csv(
    REPORT_DIR / "phase3_hour_profile.csv",
    ["local_hour", "observations", "mean_load_mw", "min_load_mw", "max_load_mw"],
    [dict(local_hour=key, **value) for key, value in sorted(hourly.items())],
)
write_csv(
    REPORT_DIR / "phase3_weekday_profile.csv",
    ["weekday", "observations", "mean_load_mw", "min_load_mw", "max_load_mw"],
    [dict(weekday=key, **value) for key, value in sorted(weekday.items())],
)
write_csv(
    REPORT_DIR / "phase3_season_profile.csv",
    ["season", "observations", "mean_load_mw", "min_load_mw", "max_load_mw"],
    [dict(season=key, **value) for key, value in sorted(season.items())],
)
write_csv(
    REPORT_DIR / "phase3_temperature_bins.csv",
    ["lower_c", "upper_c", "observations", "mean_load_mw", "min_load_mw", "max_load_mw"],
    [dict(lower_c=key, **value) for key, value in sorted(temperature_bins.items())],
)


def pearson(x, y):
    x_mean, y_mean = mean(x), mean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y)
    )
    return numerator / denominator


temperature_correlation = pearson(
    [row["weather_temp_c_mean"] for row in rows],
    [row["actual_load_mw"] for row in rows],
)
peak_hour = max(hourly, key=lambda key: hourly[key]["mean_load_mw"])
trough_hour = min(hourly, key=lambda key: hourly[key]["mean_load_mw"])
weekday_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
highest_weekday = max(weekday, key=lambda key: weekday[key]["mean_load_mw"])
lowest_weekday = min(weekday, key=lambda key: weekday[key]["mean_load_mw"])
highest_season = max(season, key=lambda key: season[key]["mean_load_mw"])
lowest_season = min(season, key=lambda key: season[key]["mean_load_mw"])


def svg_escape(value) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def chart(title, labels, values, x, y, width=520, height=300, bars=False):
    left, top, right, bottom = 55, 42, 20, 48
    plot_w, plot_h = width - left - right, height - top - bottom
    low, high = min(values), max(values)
    padding = max((high - low) * 0.08, 1)
    low, high = low - padding, high + padding
    parts = [f'<g transform="translate({x},{y})">', f'<text x="{width/2}" y="20" text-anchor="middle" font-size="16" font-weight="bold">{svg_escape(title)}</text>']
    parts.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#555"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#555"/>')
    for tick in (0, 0.5, 1):
        value = low + tick * (high - low)
        yy = top + plot_h * (1 - tick)
        parts.append(f'<text x="{left-6}" y="{yy+4}" text-anchor="end" font-size="10">{value:,.0f}</text>')
        parts.append(f'<line x1="{left}" y1="{yy}" x2="{left+plot_w}" y2="{yy}" stroke="#ddd"/>')
    step = plot_w / max(len(values) - 1, 1)
    points = []
    for index, value in enumerate(values):
        xx = left + index * step if len(values) > 1 else left + plot_w / 2
        yy = top + plot_h * (1 - (value - low) / (high - low))
        points.append((xx, yy))
        if bars:
            bar_w = max(plot_w / len(values) * 0.68, 3)
            parts.append(f'<rect x="{xx-bar_w/2:.1f}" y="{yy:.1f}" width="{bar_w:.1f}" height="{top+plot_h-yy:.1f}" fill="#4c78a8"/>')
        else:
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.5" fill="#4c78a8"/>')
    if not bars:
        parts.append(f'<polyline points="{" ".join(f"{xx:.1f},{yy:.1f}" for xx, yy in points)}" fill="none" stroke="#4c78a8" stroke-width="2"/>')
    for index, label in enumerate(labels):
        if len(labels) > 12 and index % 3:
            continue
        xx = left + index * step if len(values) > 1 else left + plot_w / 2
        parts.append(f'<text x="{xx:.1f}" y="{top+plot_h+18}" text-anchor="middle" font-size="10">{svg_escape(label)}</text>')
    parts.append("</g>")
    return "".join(parts)


hour_keys = sorted(hourly)
weekday_keys = sorted(weekday)
season_order = [key for key in ["winter", "spring", "summer", "autumn"] if key in season]
temp_keys = sorted(temperature_bins)
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="690" viewBox="0 0 1100 690">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="550" y="28" text-anchor="middle" font-size="20" font-weight="bold">Spain electricity demand exploration</text>',
    chart("Mean demand by local hour (MW)", hour_keys, [hourly[key]["mean_load_mw"] for key in hour_keys], 20, 45),
    chart("Mean demand by weekday (MW)", [weekday_names[key][:3] for key in weekday_keys], [weekday[key]["mean_load_mw"] for key in weekday_keys], 560, 45, bars=True),
    chart("Mean demand by season (MW)", [key.title() for key in season_order], [season[key]["mean_load_mw"] for key in season_order], 20, 370, bars=True),
    chart("Mean demand by 5°C temperature bin (MW)", [f"{key}–{key+5}" for key in temp_keys], [temperature_bins[key]["mean_load_mw"] for key in temp_keys], 560, 370),
    '</svg>',
]
(REPORT_DIR / "phase3_exploration.svg").write_text("".join(svg), encoding="utf-8")


summary = f"""# Phase 3 — Exploration

This report uses `{len(rows):,}` rows with non-missing actual demand and equal-weight five-city temperature.

## Results

- Mean demand is lowest at local hour **{trough_hour:02d}:00** ({hourly[trough_hour]['mean_load_mw']:,.0f} MW) and highest at **{peak_hour:02d}:00** ({hourly[peak_hour]['mean_load_mw']:,.0f} MW).
- The highest-mean weekday is **{weekday_names[highest_weekday]}** ({weekday[highest_weekday]['mean_load_mw']:,.0f} MW); the lowest is **{weekday_names[lowest_weekday]}** ({weekday[lowest_weekday]['mean_load_mw']:,.0f} MW).
- The highest-mean season is **{highest_season.title()}** ({season[highest_season]['mean_load_mw']:,.0f} MW); the lowest is **{lowest_season.title()}** ({season[lowest_season]['mean_load_mw']:,.0f} MW).
- The raw Pearson correlation between same-hour temperature and demand is **{temperature_correlation:.3f}**. This is not used as a causal claim because calendar, season, and hour are confounded with temperature.
- Demand is noticeably higher in the warmest bins: the 30–35°C bin averages {temperature_bins.get(30, {'mean_load_mw': float('nan')})['mean_load_mw']:,.0f} MW, versus {temperature_bins.get(15, {'mean_load_mw': float('nan')})['mean_load_mw']:,.0f} MW in the 15–20°C bin. Sparse edge bins are interpreted cautiously.

## Modeling implications

- Hour and weekday should be explicit calendar features; the hourly profile is strongly non-flat.
- Temperature should not be represented only as a linear term. Heating and cooling degree features can express the U-shaped relationship while remaining interpretable.
- These plots describe the target and do not determine the train/validation/test split. The chronological split remains 2015–2016 / 2017 / 2018.

## Outputs

- `phase3_hour_profile.csv`
- `phase3_weekday_profile.csv`
- `phase3_season_profile.csv`
- `phase3_temperature_bins.csv`
- `phase3_exploration.svg`
"""
(REPORT_DIR / "phase3_summary.md").write_text(summary, encoding="utf-8")
print(summary)

