from datetime import timedelta

from scout.analysis import count_skills, demand_stats, pay_stats
from tests.conftest import NOW, make_posting


def paid(i, amount, **fields):
    return make_posting(i, salary_min=amount, salary_max=amount, **fields)


def test_no_salary_at_all_gives_no_figures():
    pay = pay_stats([make_posting(1), make_posting(2)], "us")
    assert pay.postings_with_pay == 0
    assert pay.disclosure_rate == 0
    assert pay.median is None and pay.p25 is None


def test_adzuna_estimates_are_left_out():
    pay = pay_stats([paid(1, 100_000), paid(2, 900_000, salary_is_predicted=True)], "us")
    assert pay.postings_with_pay == 1
    assert pay.estimated_by_adzuna == 1
    assert pay.median == 100_000


def test_hourly_rates_become_annual_and_unclear_values_are_dropped():
    pay = pay_stats([paid(1, 50), paid(2, 5_000), paid(3, 120_000)], "us")
    assert pay.converted_from_hourly == 1  # 50/hour -> 104,000/year
    assert pay.dropped_unclear == 1  # 5,000 is neither
    assert pay.median == 112_000


def test_limits_depend_on_currency():
    # 50,000 is a normal US salary, but too low for an annual INR salary and too high for an hourly one.
    assert pay_stats([paid(1, 50_000)], "us").postings_with_pay == 1
    assert pay_stats([paid(1, 50_000)], "in").dropped_unclear == 1


def test_salary_range_uses_its_midpoint():
    pay = pay_stats([make_posting(1, salary_min=100_000, salary_max=140_000)], "gb")
    assert pay.median == 120_000
    assert pay.currency == "GBP"


def test_postings_dated_slightly_in_the_future_count_as_new():
    stats = demand_stats([make_posting(1, created=NOW + timedelta(hours=5))], now=NOW)
    assert stats.newest_days_ago == 0


def test_skills_count_once_per_posting_with_spellings_merged():
    counts = count_skills([["SQL", "sql", "Postgres"], ["PostgreSQL", "MS Excel"], ["Excel"]])
    by_name = {c.name: c.postings for c in counts}
    assert by_name == {"SQL": 1, "PostgreSQL": 2, "Excel": 2}
