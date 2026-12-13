"""Institutional short reports require independent, contiguous disclosure coverage."""
import datetime as dt
from types import SimpleNamespace

import pytest

import JQuamtsScreeningBot as bot
from test_universe_integration import current_snapshot


def report(day, ratio=.06, code="10010", holder="Fund"):
    return {"Code": code, "DiscDate": day, "CalcDate": day,
            "SSName": holder, "ShrtPosToSO": ratio}


@pytest.fixture
def history(tmp_path, monkeypatch):
    store, snap = current_snapshot(tmp_path)
    cutoff = bot.timestamp(snap["information_cutoff"])
    monkeypatch.setattr(bot, "now_jst", lambda: cutoff)
    calendar = bot.bundle_rows(store, snap["globals"]["calendar"])
    sessions = sorted(bot._short_sessions(calendar, cutoff.date()))
    assert sessions[0] == "2026-07-29" and sessions[-1] == "2026-10-27"
    for item in snap["symbols"].values():
        item["checked_price_date"] = snap["price_asof_date"]
    snap["symbols"]["1001"]["short"] = store.put({
        "status": "complete", "rows": [report("2026-08-03")],
        "provenance": "prior_short_history_plus_complete_date_updates"})
    calls, responses = [], {}

    def fetch(endpoint, params):
        if endpoint == bot.SHORT_ENDPOINT:
            day = params["disc_date"]
            calls.append(day)
            rows = responses.get(day, [])
            if isinstance(rows, Exception):
                raise rows
        elif endpoint == "equities/bars/daily":
            rows = [row for item in snap["symbols"].values()
                    for row in bot.bundle_rows(store, item["prices"]) if row["Date"] == params["date"]]
        else:
            rows = []
        return {"status": "complete", "endpoint": endpoint, "params": params, "rows": rows,
                "collected_at": cutoff.isoformat()}

    client = SimpleNamespace(store=store, fetch=fetch)

    def update(source):
        return bot.update_daily(client, source_snapshot=source, promote=False,
                                global_context=(snap["globals"], cutoff.date()))

    return SimpleNamespace(store=store, snap=snap, sessions=sessions, calls=calls, responses=responses,
                           update=update, client=client, calendar=calendar, asof=cutoff.date())


def evaluated(history, snap):
    rows, _, meta = bot.score_snapshot(history.store, snap, bot.Config())
    return next(row for row in rows if row["code"] == "1001"), meta


def test_legacy_false_complete_is_not_used_then_rebuilt_once_per_day(history):
    h = history
    old_ref = h.snap["symbols"]["1001"]["short"]
    row, meta = evaluated(h, h.snap)
    assert row["short_report_status"] == "coverage_unverified"
    assert row["short_report_observed_ratio_sum"] is None
    assert "institutional_short_coverage_incomplete" in row["registration_a_warnings"]
    assert meta["institutional_short_coverage"]["unverified_count"] == len(h.snap["symbols"])

    h.responses.update({"2026-08-03": [report("2026-08-03")],
                        "2026-09-01": [report("2026-09-01", .004)],
                        "2026-10-22": [report("2026-10-22", .007, holder="Fund2")]})
    fixed = h.update(h.snap)
    assert h.calls == h.sessions
    assert h.snap["symbols"]["1001"]["short"] == old_ref
    assert h.store.get(old_ref)["rows"] == [report("2026-08-03")]
    row, meta = evaluated(h, fixed)
    assert row["short_report_status"] == "complete"
    assert row["short_report_missing_sessions"] == 0
    assert row["short_report_observed_ratio_sum"] == pytest.approx(.007)
    assert meta["institutional_short_coverage"]["complete_count"] == len(h.snap["symbols"])

    # Rechecking the recent overlap is authoritative even if the event was withdrawn.
    h.calls.clear()
    h.responses["2026-10-22"] = []
    second = h.update(fixed)
    assert h.calls == [d for d in h.sessions if d >= "2026-10-21"]
    row, _ = evaluated(h, second)
    assert row["short_report_observed_ratio_sum"] == 0
    assert row["short_report_active_holders"] == 0


@pytest.mark.parametrize("failure", [
    bot.CollectionError("HTTP 503"), [report("2026-09-02")],
    [report("2026-09-01", None)], [{**report("2026-09-01"), "CalcDate": None}],
    [report("2026-09-01", .0102), report("2026-09-01", 0.)],
])
def test_failed_or_mismatched_day_is_retried_even_outside_overlap(history, failure):
    h = history
    h.responses["2026-08-03"] = [report("2026-08-03")]
    h.responses["2026-09-01"] = failure
    partial = h.update(h.snap)
    blob = h.store.get(partial["symbols"]["1001"]["short"])
    assert blob["status"] == "partial_daily_only"
    assert blob["missing_disc_dates"] == ["2026-09-01"]
    if isinstance(failure, list) and failure[0]["DiscDate"] == "2026-09-01":
        # The malformed data for one instrument must not disable the entire market.
        assert h.store.get(partial["symbols"]["1002"]["short"])["status"] == "complete"
    row, _ = evaluated(h, partial)
    assert row["short_report_observed_ratio_sum"] is None
    assert row["short_report_missing_sessions"] == 1
    h.calls.clear()
    h.responses["2026-09-01"] = [report("2026-09-01", .011)]
    fixed = h.update(partial)
    assert h.calls == ["2026-09-01"] + [d for d in h.sessions if d >= "2026-10-21"]
    row, _ = evaluated(h, fixed)
    assert row["short_report_observed_ratio_sum"] == pytest.approx(.011)


def test_conflicting_holder_ratios_are_order_independent_until_superseded():
    same_day = [report("2026-11-27", 0.), report("2026-11-27", .0102)]
    days = {"2026-11-27", "2026-11-30"}
    for events in (same_day, same_day[::-1]):
        rows = bot.merge_daily_rows([], events, "short")
        assert len(rows) == 2
        _, ratios, invalid = bot._short_positions(rows, "10010", days)
        assert ratios == [] and invalid == {"2026-11-27"}
        _, ratios, invalid = bot._short_positions(rows + [report("2026-11-30", .015)], "10010", days)
        assert ratios == [.015] and not invalid


def test_same_day_reports_preserve_disclosure_times_for_replay():
    day = "2026-11-27"
    rows = [{**report(day, ratio), "DiscTime": time} for time, ratio in
            [("09:00:00", .06), ("12:00:00", .004), ("15:00:00", .06)]]
    for events in (rows, rows[::-1]):
        merged = bot.merge_daily_rows([], events, "short")
        for hour, expected in [(10, [.06]), (13, []), (16, [.06])]:
            cutoff = dt.datetime(2026, 11, 27, hour, tzinfo=bot.JST)
            _, ratios, invalid = bot._short_positions(merged, "10010", {day}, cutoff)
            assert ratios == expected and not invalid


def test_recheck_failure_invalidates_previous_success_and_preserves_parent(history):
    h = history
    h.responses["2026-10-22"] = [report("2026-10-22")]
    good = h.update(h.snap)
    h.responses["2026-10-22"] = bot.CollectionError("HTTP 503")
    partial = h.update(good)
    original = good["symbols"]["1001"]["short"]
    blob = h.store.get(partial["symbols"]["1001"]["short"])
    assert blob["parent_ref"] == original
    assert h.store.get(original)["rows"] == [report("2026-10-22")]
    assert blob["missing_disc_dates"] == ["2026-10-22"]
    assert blob["status"] != "complete"


def test_original_90_day_response_requires_matching_code_and_complete_calendar(history):
    h = history
    full = {"status": "complete", "endpoint": bot.SHORT_ENDPOINT,
            "params": {"code": "10010", "disc_date_from": h.sessions[0], "disc_date_to": h.sessions[-1]},
            "rows": [report("2026-08-03"), report("2026-10-27", .004)]}
    h.snap["symbols"]["1001"]["short"] = h.store.put(full)
    row, _ = evaluated(h, h.snap)
    # Date-only releases are invisible at 19:00 on their disclosure date.
    assert row["short_report_observed_ratio_sum"] == pytest.approx(.06)
    assert not bot._short_covered_dates(full, "10020", set(h.sessions))
    assert not bot._short_sessions([r for r in h.calendar if r["Date"] != "2026-09-01"], h.asof)


@pytest.mark.parametrize("error", [bot.AuthError("HTTP 401"), bot.CollectionError("daily_self_quota_reached")])
def test_short_update_never_swallows_credentials_or_quota_errors(history, error):
    h = history
    h.responses[h.sessions[0]] = error
    with pytest.raises(type(error), match=str(error)):
        h.update(h.snap)
