"""NSE cash-market dates and conservative daily candle completion cutoffs."""
from datetime import date, datetime, time, timedelta
from functools import lru_cache

from .config import IST

# NSE/CMTR/71775 and supplemental election holiday NSE/CMTR/72260.
_HOLIDAYS = frozenset(date.fromisoformat(f"2026-{day}") for day in (
    "01-15", "01-26", "03-03", "03-26", "03-31", "04-03", "04-14", "05-01", "05-28",
    "06-26", "09-14", "10-02", "10-20", "11-10", "11-24", "12-25",
))
# Union Budget (NSE/CMTR/72349) and Muhurat (NSE/CMTR/76941).
_SPECIAL_CLOSES = {date(2026, 2, 1): time(15, 30), date(2026, 11, 8): time(15, 30)}
_CALENDAR_START = date(2026, 1, 1)
_CALENDAR_END = date(2026, 12, 31)


def calendar_covers(day: date) -> bool:
    return _CALENDAR_START <= day <= _CALENDAR_END


@lru_cache(maxsize=366)
def daily_session_close(day: date) -> datetime | None:
    if not calendar_covers(day):
        return None
    close = _SPECIAL_CLOSES.get(day)
    if close is None:
        if day.weekday() >= 5 or day in _HOLIDAYS:
            return None
        # Allow the closing auction to finish for all cash securities. NSE
        # CAS FAQs: initial timings (NSE/CMTR/74466) and CAS 2.0 from Dec 7.
        if day >= date(2026, 12, 7):
            close = time(15, 40)
        elif day >= date(2026, 8, 3):
            close = time(15, 35)
        else:
            close = time(15, 30)
    return datetime.combine(day, close, tzinfo=IST)


def latest_completed_session(now: datetime) -> datetime | None:
    local = now.astimezone(IST)
    day = local.date()
    while calendar_covers(day):
        close = daily_session_close(day)
        if close is not None and close <= local:
            return close
        day -= timedelta(days=1)
    return None
