"""Time rules for the 12:00 Europe/Madrid day-ahead forecast."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


SPAIN_TZ = ZoneInfo("Europe/Madrid")


def parse_aware(value: str | datetime) -> datetime:
    """Parse an offset-aware ISO timestamp and return an aware datetime."""

    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Timestamp must include a UTC offset: {value}")
    return parsed


def as_utc(value: str | datetime) -> datetime:
    return parse_aware(value).astimezone(timezone.utc)


def as_spain(value: str | datetime) -> datetime:
    return parse_aware(value).astimezone(SPAIN_TZ)


def forecast_cutoff(target_time: str | datetime) -> datetime:
    """Return the local 12:00 cutoff for a target hour on the next day."""

    target_local = as_spain(target_time)
    cutoff_date = target_local.date() - timedelta(days=1)
    return datetime.combine(cutoff_date, time(12, 0), tzinfo=SPAIN_TZ)


def assert_features_known_at_cutoff(
    target_time: str | datetime,
    feature_times: list[str | datetime],
) -> None:
    """Raise if any feature timestamp is after the issue-time cutoff.

    The comparison is done in UTC, so the check remains correct across daylight
    saving transitions and across source files with different offsets.
    """

    cutoff_utc = forecast_cutoff(target_time).astimezone(timezone.utc)
    future = [as_utc(value) for value in feature_times if as_utc(value) > cutoff_utc]
    if future:
        raise ValueError(
            f"Feature timestamp {future[0].isoformat()} is after cutoff "
            f"{cutoff_utc.isoformat()} for target {as_utc(target_time).isoformat()}"
        )

