"""Regression checks for daily coverage and scoped, staged workflow inputs."""
import copy
import datetime as dt
import json
from types import SimpleNamespace

import pytest

import JQuamtsScreeningBot as bot


def source_fixture(tmp_path, monkeypatch, *, financial_day='2026-09-30'):
    monkeypatch.setattr(bot, 'now_jst', lambda: dt.datetime(2026, 10, 1, 19, tzinfo=bot.JST))
    store = bot.Store(tmp_path / 'cache')
    calendar = []
    day = dt.date(2026, 8, 1)
    while day <= dt.date(2026, 10, 15):
        calendar.append({'Date': str(day), 'HolDiv': '1' if day.weekday() < 5 else '0'})
        day += dt.timedelta(days=1)
    master = [{'Code': '99990', 'CoName': 'Example', 'Mkt': '0111', 'S33': '5250',
               'ProdCat': '011', 'Date': '2026-10-01'},
              {'Code': '88880', 'CoName': 'Professional market', 'Mkt': '0105', 'S33': '5250',
               'ProdCat': '011', 'Date': '2026-10-01'}]
    def bundle(rows):
        return store.put({'status': 'complete', 'rows': rows})
    globals_ = {'calendar': bundle(calendar), 'master': bundle(master),
                'topix': bundle([{'Date': '2026-10-01', 'C': 3000}])}
    item = {'complete': True, 'checked_price_date': '2026-09-11',
            'financial_checked_through': financial_day, 'earnings_checked_through': financial_day,
            'last_full_price_at': '2026-09-11T19:00:00+09:00',
            'last_full_financial_at': '2026-09-11T19:00:00+09:00',
            'prices': bundle([{'Code': '99990', 'Date': '2026-09-11', 'C': 100}]),
            'summary': bundle([{'Code': '99990', 'DiscDate': '2026-08-01', 'DiscNo': 'old'}]),
            'earnings': bundle([])}
    snap = {'schema': bot.CACHE_SCHEMA, 'snapshot_id': 'original', 'status': 'complete',
            'globals': globals_, 'price_asof_date': '2026-09-11',
            'information_cutoff': '2026-09-30T19:00:00+09:00',
            'screening_scope': {'kind': 'retail_ordinary', 'included_codes': ['9999'],
                                'excluded': [{'code': '8888', 'reason': 'tokyo_pro_market'}]},
            'symbols': {'9999': item}}
    store.save_snapshot(snap, promote=True)
    monkeypatch.setattr(bot, 'collect_globals', lambda client: (globals_, dt.date(2026, 10, 1)))
    calls = []
    def fetch(endpoint, params):
        calls.append((endpoint, params.copy()))
        rows = []
        if endpoint == 'equities/bars/daily':
            rows = [{'Code': '99990', 'Date': params['date'], 'C': 101}]
        elif endpoint == 'fins/summary' and params['date'] == '2026-09-30':
            rows = [{'Code': '99990', 'DiscDate': params['date'], 'DiscNo': 'new', 'NP': '1000'}]
        return {'status': 'complete', 'rows': rows}
    return SimpleNamespace(store=store, fetch=fetch), snap, globals_, calls


def test_newer_financial_clock_cannot_skip_missing_price_dates(tmp_path, monkeypatch):
    client, source, globals_, calls = source_fixture(tmp_path, monkeypatch)
    updated = bot.update_daily(client, source_snapshot=source,
                               global_context=(globals_, dt.date(2026, 10, 1)), promote=False)
    price_days = [p['date'] for endpoint, p in calls if endpoint == 'equities/bars/daily']
    assert '2026-09-14' in price_days
    assert '2026-09-29' in price_days
    assert updated['daily_update_window']['from'] == '2026-09-05'
    assert updated['symbols']['9999']['last_full_financial_at'] == source['symbols']['9999']['last_full_financial_at']
    assert updated['symbols']['9999']['last_full_price_at'] == source['symbols']['9999']['last_full_price_at']
    summary = client.store.get(updated['symbols']['9999']['summary'])['rows']
    assert {r['DiscNo'] for r in summary} == {'old', 'new'}
    assert client.store.snapshot()['snapshot_id'] == 'original'
    assert client.store.snapshot(updated['snapshot_id'])['status'] == 'complete'


def test_earnings_clock_and_overlap_are_not_skipped(tmp_path, monkeypatch):
    client, source, globals_, calls = source_fixture(tmp_path, monkeypatch)
    source['symbols']['9999']['earnings_checked_through'] = '2026-09-01'
    updated = bot.update_daily(client, source_snapshot=source, global_context=(globals_, dt.date(2026, 10, 1)), promote=False)
    assert updated['daily_update_window']['from'] == '2026-08-26'
    assert ('fins/earnings-date', {'date': '2026-09-02'}) in calls


def test_explicit_start_must_not_skip_price_coverage(tmp_path, monkeypatch):
    client, source, _, _ = source_fixture(tmp_path, monkeypatch)
    with pytest.raises(bot.CollectionError, match='skip unverified'):
        bot.update_daily(client, dt.date(2026, 9, 30), source_snapshot=source)
    assert client.store.snapshot()['snapshot_id'] == 'original'


def test_latest_empty_price_is_unavailable_not_fresh(tmp_path, monkeypatch):
    client, source, _, _ = source_fixture(tmp_path, monkeypatch)
    original_fetch = client.fetch
    def fetch(endpoint, params):
        if endpoint == 'equities/bars/daily' and params['date'] == '2026-10-01':
            return {'status': 'complete', 'rows': []}
        return original_fetch(endpoint, params)
    client.fetch = fetch
    updated = bot.update_daily(client)
    assert updated['status'] == 'partial_universe'
    assert updated['pending_count'] == 1
    assert updated['symbols']['9999']['complete'] is False
    assert updated['symbols']['9999']['failure_reason'] == 'latest_price_row_missing'
    assert updated['symbols']['9999']['checked_price_date'] == '2026-09-11'


@pytest.mark.parametrize('rows,reason', [
    ([], 'latest_price_row_missing'),
    ([{'Code':'99990', 'Date':'2026-10-01', 'C':None}], 'latest_price_close_missing_or_invalid'),
])
def test_same_day_retry_requires_a_close_in_this_response(tmp_path, monkeypatch, rows, reason):
    client, _, _, _ = source_fixture(tmp_path, monkeypatch)
    first = bot.update_daily(client)
    assert first['symbols']['9999']['complete'] is True
    fetch = client.fetch
    client.fetch = lambda ep, p: ({'status':'complete', 'rows':rows}
        if ep == 'equities/bars/daily' and p['date'] == '2026-10-01' else fetch(ep, p))
    second = bot.update_daily(client)
    item = second['symbols']['9999']
    assert item['complete'] is False
    assert item['failure_reason'] == reason
    assert item['checked_price_date'] is None
    prices = bot.bundle_rows(client.store, item['prices'])
    assert [r for r in prices if r['Date'] == '2026-10-01'] == rows


def test_frozen_valuation_without_usable_target_stock_cannot_replace_report(tmp_path, monkeypatch):
    client, snap, _, _ = source_fixture(tmp_path, monkeypatch)
    output = tmp_path/'output'
    output.mkdir()
    pointer = output/'latest_run.json'
    pointer.write_bytes(b'previous-publication')
    snap['snapshot_id'] = 'empty_valuation'
    # Even a valid valuation for the excluded PRO market cannot certify this universe.
    snap['globals']['valuation'] = client.store.put({'status':'complete', 'rows':[
        {'Code':'88880', 'Date':'2026-10-01', 'MktCap':100000}]})
    snap['price_asof_date'] = '2026-10-01'
    snap['information_cutoff'] = '2026-10-01T19:00:00+09:00'
    client.store.save_snapshot(snap, promote=False)
    with pytest.raises(bot.DataError, match='valuation_no_usable_market_caps'):
        bot.analyze_store(client.store, bot.Config(), output, snapshot_id=snap['snapshot_id'], require_current=True)
    assert pointer.read_bytes() == b'previous-publication'
    assert not (output/'history').exists()


@pytest.mark.parametrize('one_missing', [False, True])
def test_current_report_with_no_b_candidates_and_usable_market_caps_can_publish(tmp_path, monkeypatch, one_missing):
    from test_universe_integration import current_snapshot

    store, snap = current_snapshot(tmp_path)
    monkeypatch.setattr(bot, 'now_jst', lambda: bot.timestamp(snap['information_cutoff']))
    codes = sorted(snap['symbols'])
    valuation = [{'Code':c+'0', 'Date':snap['price_asof_date'], 'MktCap':100_000}
                 for c in (codes[1:] if one_missing else codes)]
    snap['globals']['valuation'] = store.put({'status':'complete', 'rows':valuation})
    store.save_snapshot(snap, promote=False)
    cfg = bot.Config(REGISTRATION_RULES={'B_MIN_SHORT_TO_VOLUME_20BD':1000.})
    output = tmp_path/'published'
    path = bot.analyze_store(store, cfg, output, snapshot_id=snap['snapshot_id'], require_current=True)
    meta = json.loads((path/'run_manifest.json').read_text('utf-8'))
    assert json.loads((output/'latest_run.json').read_text('utf-8'))['run_id'] == path.name
    assert meta['registration_counts']['b']['eligible_count'] == 0
    assert meta['complete_symbol_count'] == len(codes)
    # A requires five valid sector peers, whereas B's valuation uses absolute limits.
    assert meta['registration_evaluable_counts'] == {'a':0 if one_missing else 5, 'b':4 if one_missing else 5}
    assert meta['run_status'] == ('partial_universe' if one_missing else 'complete')


def test_partial_liquidity_inputs_keep_observed_failures_and_legacy_review(tmp_path):
    from test_universe_integration import current_snapshot

    store, snap = current_snapshot(tmp_path)
    for code, column, observed in [('1001','Vo',1), ('1002','Va',1), ('1003','Vo',1_000_000)]:
        item = snap['symbols'][code]
        blob = store.get(item['prices'])
        other = 'Va' if column == 'Vo' else 'Vo'
        for row in blob['rows'][-30:]:
            row[column] = observed
            row[other] = None
        item['prices'] = store.put(blob)
    rows, _, _ = bot.score_snapshot(store, snap, bot.Config())
    by_code = {row['code']:row for row in rows}
    for code, unavailable in [('1001','adv_jpy_20d'), ('1002','avg_volume_30d')]:
        row = by_code[code]
        assert row['liquidity_ok'] is False
        assert row['candidate_lane'] == 'data_review'
        assert 'liquidity_unknown' in row['gate_reasons']
        assert 'liquidity_failed' not in row['gate_reasons']
        for lane in ('a','b'):
            assert row[f'registration_{lane}_status'] == 'excluded'
            assert 'liquidity_ok_failed' in row[f'registration_{lane}_reasons']
            assert 'liquidity_unavailable:' + unavailable in row[f'registration_{lane}_input_issues']
            assert row[f'registration_{lane}_inputs_complete'] is False
    assert by_code['1003']['liquidity_ok'] is None
    assert by_code['1003']['registration_a_status'] == 'hold'
    assert by_code['1004']['liquidity_ok'] is True


def test_fatal_update_does_not_publish_new_snapshot(tmp_path, monkeypatch):
    client, _, _, _ = source_fixture(tmp_path, monkeypatch)
    def fail(endpoint, params):
        raise bot.CollectionError('HTTP 503 retry_exhausted')
    client.fetch = fail
    with pytest.raises(bot.CollectionError):
        bot.update_daily(client)
    assert client.store.snapshot()['snapshot_id'] == 'original'
    snapshots = list((client.store.root / 'snapshots').glob('*.json'))
    assert len(snapshots) == 2


def test_scope_is_explicit_and_does_not_change_legacy_master(tmp_path, monkeypatch):
    client, source, _, _ = source_fixture(tmp_path, monkeypatch)
    rows = bot.bundle_rows(client.store, source['globals']['master'])
    assert bot._snapshot_stock_counts(client.store, source) == (1, 1)
    current = bot.screening_master_records(rows, source)
    assert current[1]['instrument_type'] == 'out_of_scope'
    assert current[1]['master_reason'] == 'tokyo_pro_market'
    old = copy.deepcopy(source)
    old.pop('screening_scope')
    assert bot.screening_master_records(rows, old)[1]['instrument_type'] == 'stock'
    assert bot._snapshot_stock_counts(client.store, old) == (2, 1)


@pytest.mark.parametrize('status,age', [('diagnostic_only', 0), ('complete', 1), ('complete', None)])
def test_current_screening_cannot_publish_stale_or_unverified_result(tmp_path, monkeypatch, status, age):
    client, source, _, _ = source_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(bot, 'score_snapshot', lambda *args: ([], {}, {
        'run_status': status, 'registration_price_age_bd': age, 'global_issues': []}))
    def forbidden(*args, **kwargs):
        pytest.fail('Unverified analysis must not publish or replace saved results')
    monkeypatch.setattr(bot, 'write_run', forbidden)
    with pytest.raises(bot.DataError, match='not_current_or_verified'):
        bot.analyze_store(client.store, bot.Config(), tmp_path/'output', require_current=True)


def test_market_day_change_during_report_writing_blocks_publication(tmp_path, monkeypatch):
    client, source, _, _ = source_fixture(tmp_path, monkeypatch)
    meta = {'run_status': 'complete', 'registration_price_age_bd': 0, 'global_issues': [],
            'price_asof_date': '2026-10-01'}
    monkeypatch.setattr(bot, 'score_snapshot', lambda *args: ([], {}, meta))
    def write(records, stats, metadata, output, top, publication_check):
        monkeypatch.setattr(bot, 'now_jst', lambda: dt.datetime(2026, 10, 2, 19, tzinfo=bot.JST))
        publication_check()
        pytest.fail('A date change must stop publication')
    monkeypatch.setattr(bot, 'write_run', write)
    with pytest.raises(bot.DataError, match='date_changed_during_analysis'):
        bot.analyze_store(client.store, bot.Config(), tmp_path/'output', require_current=True)
    assert not (tmp_path/'output'/'latest_run.json').exists()


def test_opening_during_report_writing_blocks_publication(tmp_path, monkeypatch):
    client, source, _, _ = source_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(bot, 'now_jst', lambda: dt.datetime(2026, 10, 2, 8, 55, tzinfo=bot.JST))
    meta = {'run_status': 'complete', 'registration_price_age_bd': 0, 'global_issues': [],
            'price_asof_date': '2026-10-01', 'next_trade_date': '2026-10-02'}
    monkeypatch.setattr(bot, 'score_snapshot', lambda *args: ([], {}, meta))
    def write(records, stats, metadata, output, top, publication_check):
        monkeypatch.setattr(bot, 'now_jst', lambda: dt.datetime(2026, 10, 2, 9, 10, tzinfo=bot.JST))
        publication_check()
        pytest.fail('A passed entry session must stop publication')
    monkeypatch.setattr(bot, 'write_run', write)
    with pytest.raises(bot.DataError, match='entry_session_changed_during_analysis'):
        bot.analyze_store(client.store, bot.Config(), tmp_path/'output', require_current=True)
    assert not (tmp_path/'output'/'latest_run.json').exists()


def test_historical_failure_registry_does_not_mislabel_scoped_current_run(tmp_path, monkeypatch):
    client, _, _, _ = source_fixture(tmp_path, monkeypatch)
    bot.atomic_json(client.store.root/'collection_failures.json', {
        'schema': 'jq-collection-failures-v1', 'failures': {
            '8888': {'reason': 'summary_empty_http200'},
            '9999': {'reason': 'old_failure_since_recovered'}}})
    status = bot.collection_status(client.store)
    assert status['total'] == status['complete'] == 1
    assert status['terminal_failures'] == 0
    assert status['legacy_terminal_failures'] == 2
    assert status['scope_excluded'] == 1


@pytest.mark.parametrize('option,value', [('--asof','2026-09-11'),('--code','9999'),('--refresh-days','0')])
def test_screen_rejects_advanced_overrides_before_starting_network(tmp_path, monkeypatch, option, value):
    args = bot.build_parser().parse_args(['--phase','screen','--cache-dir',str(tmp_path/'cache'),option,value])
    monkeypatch.setattr(bot.jq_screening_workflow, 'run_screening', lambda *a: pytest.fail('must reject first'))
    with pytest.raises(bot.DataError):
        bot.dispatch(args, bot.Config())
