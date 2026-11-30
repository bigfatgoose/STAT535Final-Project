"""Audit date sets, native return endpoints, and runs of omitted intervals.

For sorted common price dates s[k], inspect (s[k-1], s[k]). It is a
strictly matched native interval iff neither market has an interior record.
This module does not infer a missing price from an absent date, fit a model,
or silently reinterpret observations as a complete exchange calendar.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_primary(root, spec, selection):
    """Read original row numbers; reject duplicate dates / missing prices."""
    rows = {}
    with (root / spec['raw_path']).open(encoding=spec['encoding'], newline='') as f:
        for _ in range(spec['skiprows']):
            next(f)
        reader = csv.DictReader(f)
        for line, row in enumerate(reader, spec['skiprows'] + 2):
            if selection.get('ticker') and row['tic'] != selection['ticker']:
                continue
            d = row[spec['date_column']]
            date.fromisoformat(d)
            assert d not in rows, ('duplicate date', d)
            price = float(row[selection['price_column']])
            assert 0 < price < float('inf'), ('invalid price', d)
            rows[d] = {'price': price, 'source_line': line}
    return rows


def run(root):
    root = Path(root)
    config_path = root / 'configs/calendar_audit.json'
    config = json.loads(config_path.read_text())
    sources = json.loads((root / config['source_config']).read_text())
    e1 = json.loads((root / config['experiment1_config']).read_text())
    protected = {}
    for spec in sources['sources'] + [sources['proposal']]:
        for key in ['original_path', 'raw_path']:
            path = spec[key]
            assert sha(root / path) == spec['sha256'], path
            protected[path] = spec['sha256']
    raw = {m: read_primary(root, next(s for s in sources['sources']
                                    if s['id'] == e1[f'primary_{m.lower()}']['source']),
                           e1[f'primary_{m.lower()}']) for m in ['US', 'CA']}
    lo = max(min(v) for v in raw.values())
    hi = min(max(v) for v in raw.values())
    dates = {m: sorted(d for d in v if lo <= d <= hi) for m, v in raw.items()}
    sets = {m: set(v) for m, v in dates.items()}
    common = sorted(sets['US'] & sets['CA'])
    only = {m: sorted(sets[m] - sets['CA' if m == 'US' else 'US']) for m in sets}
    # Independent pandas reconciliation against the already validated E1 trace.
    trace = pd.read_csv(root / 'data/interim/experiment1/cleaning_trace.csv',
                        float_precision='round_trip')
    for m in dates:
        part = trace.loc[trace.market.eq(m)].set_index('date')
        assert set(part.index) == set(raw[m]) and part.index.is_unique
        for d, r in raw[m].items():
            assert part.loc[d, 'price'] == r['price']
            assert part.loc[d, 'source_line'] == r['source_line']
    common_saved = pd.read_csv(root / 'data/processed/experiment1/common_price_endpoints.csv')
    assert common == common_saved.date.tolist()
    prev = {m: dict(zip(dates[m][1:], dates[m][:-1])) for m in dates}
    intervals = []
    for i, (s, e) in enumerate(zip(common[:-1], common[1:])):
        interior = {m: dates[m][bisect.bisect_right(dates[m], s):
                                bisect.bisect_left(dates[m], e)] for m in dates}
        a, b = prev['US'][e], prev['CA'][e]
        affected = a != b
        assert affected == bool(interior['US'] or interior['CA'])
        r = {'interval_id': i, 'common_start': s, 'common_end': e,
             'native_start_US': a, 'native_start_CA': b,
             'calendar_days': (date.fromisoformat(e)-date.fromisoformat(s)).days,
             'start_difference_days': abs((date.fromisoformat(a)-date.fromisoformat(b)).days),
             'affected': affected,
             'longer_native_interval': 'US' if a < b else ('CA' if b < a else 'equal'),
             'interior_dates_US': ';'.join(interior['US']),
             'interior_dates_CA': ';'.join(interior['CA']),
             'interior_count_US': len(interior['US']), 'interior_count_CA': len(interior['CA'])}
        for m in dates:
            r[f'common_start_source_line_{m}'] = raw[m][s]['source_line']
            r[f'end_source_line_{m}'] = raw[m][e]['source_line']
            r[f'native_start_source_line_{m}'] = raw[m][prev[m][e]]['source_line']
        intervals.append(r)
    frame = pd.DataFrame(intervals)
    mismatch = frame.loc[frame.affected].copy()
    joint = pd.read_csv(root / 'data/processed/experiment1/joint_returns.csv')
    strict = set(zip(joint.interval_start, joint.interval_end))
    assert strict == set(zip(frame.loc[~frame.affected].common_start,
                             frame.loc[~frame.affected].common_end))
    # A run of consecutive omitted common intervals creates ONE retained-path gap.
    runs = []
    for r in intervals:
        if not r['affected']:
            continue
        if not runs or r['interval_id'] != runs[-1][-1]['interval_id'] + 1:
            runs.append([r])
        else:
            runs[-1].append(r)
    run_table = pd.DataFrame([{'common_start': x[0]['common_start'],
                              'common_end': x[-1]['common_end'],
                              'omitted_intervals': len(x)} for x in runs])
    observed_gaps = [(end, start) for end, start in
                     zip(joint.interval_end[:-1], joint.interval_start[1:]) if end != start]
    assert observed_gaps == list(zip(run_table.common_start, run_table.common_end))
    unilateral = pd.DataFrame([{'date': d, 'observed_market': m,
                               'absent_market': 'CA' if m == 'US' else 'US',
                               'source_line': raw[m][d]['source_line'],
                               'year': int(d[:4]), 'month': int(d[5:7]),
                               'weekday': date.fromisoformat(d).strftime('%A'),
                               'cause_status': 'absent_record_not_automatically_missing_or_closed'}
                              for m in dates for d in only[m]]).sort_values('date')
    yearly = []
    for year in range(int(lo[:4]), int(hi[:4])+1):
        year_rows = frame.loc[frame.common_end.str.startswith(str(year))]
        if year_rows.empty:
            continue
        n = int(year_rows.affected.sum())
        yearly.append({'year': year, 'US_only_dates': sum(d.startswith(str(year)) for d in only['US']),
                       'CA_only_dates': sum(d.startswith(str(year)) for d in only['CA']),
                       'common_intervals': len(year_rows), 'affected_intervals': n,
                       'affected_percent': 100*n/len(year_rows)})
    summary = {'span': [lo, hi], 'price_dates': {m: len(d) for m, d in dates.items()},
               'common_price_dates': len(common), 'union_price_dates': len(sets['US'] | sets['CA']),
               'only_dates': {m: len(d) for m, d in only.items()},
               'out_of_overlap_dates': {m: len(raw[m])-len(dates[m]) for m in dates},
               'common_intervals': len(frame), 'strict_intervals': len(joint),
               'affected_intervals': len(mismatch), 'affected_percent': 100*len(mismatch)/len(frame),
               'longer_native_interval': mismatch.longer_native_interval.value_counts().to_dict(),
               'gap_runs': len(runs), 'gap_run_lengths': dict(Counter(map(len, runs))),
               'gap_percent_of_retained_transitions': 100*len(observed_gaps)/(len(joint)-1),
               'known_missing_primary_prices': 0,
               'caution': 'No missing cells does not prove that every expected trading date is present.'}
    out = root / config['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    tables = {'all_common_intervals': frame, 'mismatched_intervals': mismatch,
              'unilateral_dates': unilateral, 'gap_runs': run_table,
              'yearly_counts': pd.DataFrame(yearly),
              'monthly_counts': unilateral.groupby(['observed_market', 'month']).size().rename('count').reset_index(),
              'interval_patterns': mismatch.groupby(['interior_count_US', 'interior_count_CA']).size().rename('count').reset_index(),
              'duration_counts': frame.groupby(['affected', 'calendar_days']).size().rename('count').reset_index()}
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    assert sum(map(len, only.values())) == int(mismatch[['interior_count_US', 'interior_count_CA']].to_numpy().sum())
    for m in dates:
        assert len(dates[m])-1 == len(joint)+len(mismatch)+len(only[m])
    for path, expected in protected.items():
        assert sha(root/path) == expected
    tracked = [config_path, root/config['source_config'], root/config['experiment1_config'],
               Path(__file__), root/'scripts/audit_calendar_alignment.py',
               root/'requirements-lock.txt']
    tracked += [root/'data/interim/experiment1/cleaning_trace.csv',
                root/'data/processed/experiment1/common_price_endpoints.csv',
                root/'data/processed/experiment1/joint_returns.csv']
    result = {'status': 'passed', 'raw_hashes_before_and_after': protected,
              'checks': ['raw CSV vs E1 pandas date/price/row provenance',
                         'common price dates identical to E1', 'native interval set vs saved joint sample',
                         'omitted common interval runs vs retained path gaps',
                         'unilateral dates exhaust all interior records', 'market sample flow identities'],
              'python': sys.version, 'platform': platform.platform(), 'pandas': pd.__version__,
              'randomness_used': False, 'command': '.venv/bin/python scripts/audit_calendar_alignment.py',
              'code_config_inputs_sha256': {str(p.relative_to(root)): sha(p) for p in tracked},
              'output_sha256': {p.name: sha(p) for p in sorted(out.glob('*.csv'))}}
    result['output_sha256']['summary.json'] = sha(out/'summary.json')
    (out / 'validation.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    return summary
