"""The period the platform pages count over: a preset or any From–To range.

``?range=3m`` picks a preset; ``?from=2026-09-01&to=2026-11-30`` any range
(both inclusive, local dates). No range means this month so far, what the
pages always showed. The chart's bars follow the length: days up to two
months, weeks up to six, months beyond.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from django.utils import timezone

PRESETS = [("month", "This month"), ("3m", "Last 3 months"), ("12m", "Last 12 months"),
           ("year", "This year"), ("all", "All time")]
# GET parameters the period owns; every other one a page keeps as it is.
KEYS = ("range", "from", "to", "page")


def _months_back(day, n):
    """The same day ``n`` calendar months earlier (clamped to the month's end)."""
    y, m = divmod(day.year * 12 + day.month - 1 - n, 12)
    m += 1
    for d in (day.day, 30, 29, 28):
        try:
            return date(y, m, d)
        except ValueError:
            continue


def _first_usage():
    from apps.accounts.models import UsageEvent

    first = UsageEvent.objects.order_by("created_at").values_list("created_at", flat=True).first()
    return timezone.localtime(first).date() if first else timezone.localdate()


def _parse(value):
    try:
        return date.fromisoformat((value or "").strip()[:10])
    except ValueError:
        return None


@dataclass
class Period:
    start: date
    end: date            # inclusive
    key: str             # a preset's key, or "custom"

    @property
    def days(self):
        return (self.end - self.start).days + 1

    @property
    def unit(self):
        return "day" if self.days <= 62 else "week" if self.days <= 186 else "month"

    @property
    def label(self):
        if self.key == "month":
            return f"{self.start:%B %Y} so far"
        fmt = "%b %-d" if self.start.year == self.end.year else "%b %-d, %Y"
        return f"{self.start.strftime(fmt)} – {self.end:%b %-d, %Y}"

    @property
    def since(self):
        """The first moment counted, as an aware datetime."""
        return timezone.make_aware(datetime.combine(self.start, time.min))

    @property
    def until(self):
        """The first moment no longer counted."""
        return timezone.make_aware(datetime.combine(self.end + timedelta(days=1), time.min))

    def previous(self):
        """The same number of days just before, for the comparison."""
        return Period(self.start - timedelta(days=self.days), self.start - timedelta(days=1), "custom")

    def months(self):
        """(first day, last day counted) of each calendar month the period touches."""
        out, day = [], self.start.replace(day=1)
        while day <= self.end:
            nxt = (day + timedelta(days=32)).replace(day=1)
            out.append((max(day, self.start), min(nxt - timedelta(days=1), self.end)))
            day = nxt
        return out

    def query(self):
        """This period as GET parameters, for links that keep it."""
        if self.key == "custom":
            return f"from={self.start.isoformat()}&to={self.end.isoformat()}"
        return "" if self.key == "month" else f"range={self.key}"


def from_request(get):
    today = timezone.localdate()
    start, end = _parse(get.get("from")), _parse(get.get("to"))
    if start or end:
        end = min(end or today, today)
        start = min(start or end, end)
        return Period(start, end, "custom")
    key = get.get("range", "month")
    if key == "3m":
        return Period(_months_back(today, 3) + timedelta(days=1), today, key)
    if key == "12m":
        return Period(_months_back(today, 12) + timedelta(days=1), today, key)
    if key == "year":
        return Period(today.replace(month=1, day=1), today, key)
    if key == "all":
        return Period(min(_first_usage(), today), today, key)
    return Period(today.replace(day=1), today, "month")


def bar(get, period):
    """What the period bar draws: the presets as links that keep the page's
    other filters, and those filters as hidden fields for the From–To form."""
    keep = [(k, v) for k in get for v in get.getlist(k) if k not in KEYS and v != ""]
    from urllib.parse import urlencode

    def href(extra):
        q = urlencode(keep + extra)
        return f"?{q}" if q else "?"

    return {
        "period": period,
        "presets": [{"label": label, "on": period.key == key,
                     "href": href([] if key == "month" else [("range", key)])}
                    for key, label in PRESETS],
        "hidden": keep,
    }
