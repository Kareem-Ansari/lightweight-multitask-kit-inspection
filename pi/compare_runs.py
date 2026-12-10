#!/usr/bin/env python3
"""
Compare the repeat UAT runs.

    python3 compare_runs.py
    python3 compare_runs.py uat_results.csv uat_results_run2.csv uat_results_run3.csv

The runs answer two questions:

  REPEATABILITY   runs sharing a case list can be compared case by case.
                  Does the same staged configuration give the same
                  answer on another occasion?

  COVERAGE        runs drawn from different seeds cannot be compared case by
                  case, but they pool: more distinct fault configurations
                  means a tighter bound on the failure rate.

Runs are grouped by the case-list hash recorded in every row.
"""
import argparse
import collections
import csv
import glob
import pathlib
import statistics as stats
import sys

CORRECTNESS = {'N', 'M', 'D2', 'D3', 'D5', 'O1', 'O2', 'C', 'RT'}
CONFIGS = ['CFG-1', 'CFG-2', 'CFG-3', 'CFG-4']


def rule_of_three(n):
    return 3.0 / n * 100 if n else float('nan')


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r['_src'] = pathlib.Path(path).name
        r.setdefault('run', '')
        if not r.get('run'):
            r['run'] = '1' if 'run' not in pathlib.Path(path).stem else '?'
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*')
    ap.add_argument('--out', default='uat_comparison.txt')
    a = ap.parse_args()

    files = a.files or sorted(set(
        glob.glob('uat_results.csv') + glob.glob('uat_results_run*.csv')))
    files = [f for f in files if 'dryrun' not in f]
    if not files:
        sys.exit('no result files found')

    out = []
    def say(s=''):
        print(s); out.append(s)

    allrows = []
    for f in files:
        allrows += load(f)

    ok = [r for r in allrows
          if r['status'] == 'OK' and r['case_id'] != 'CONTROL'
          and r['stratum'] in CORRECTNESS]

    runs = sorted({r['run'] for r in ok}, key=lambda x: (len(x), x))

    say('=' * 76)
    say('RUN COMPARISON')
    say('=' * 76)
    for f in files:
        rr = [r for r in allrows if r['_src'] == f]
        shas = {r['case_list_sha'] for r in rr if r.get('case_list_sha')}
        nrun = {r['run'] for r in rr}
        acc = len({r['case_id'] for r in rr
                   if r['status'] == 'OK' and r['case_id'] != 'CONTROL'})
        skipped = len({r['case_id'] for r in rr if r['status'] == 'SKIPPED'})
        voided = len({r['case_id'] for r in rr if r['status'] == 'VOIDED'})
        say(f'  {f:28s} run {"/".join(sorted(nrun)):4s} '
            f'sha {"/".join(sorted(shas)):18s} '
            f'{acc:3d} accepted  {skipped} skipped  {voided} voided')

    # ---- per run, per config ----
    say('\n' + '-' * 76)
    say('FAILURES BY RUN AND CONFIGURATION  (correctness families only)')
    say('-' * 76)
    say(f'{"config":8s} ' + ' '.join(f'{"run " + r:>14s}' for r in runs)
        + f' {"pooled":>16s}')
    pooled = {}
    for cfg in CONFIGS:
        cells = []
        tot_n = tot_f = 0
        for r in runs:
            sel = [x for x in ok if x['config'] == cfg and x['run'] == r]
            bad = sum(1 for x in sel if x['outcome'].startswith('FAIL'))
            tot_n += len(sel); tot_f += bad
            cells.append(f'{bad:4d} / {len(sel):<4d}  ')
        pooled[cfg] = (tot_f, tot_n)
        say(f'{cfg:8s} ' + ' '.join(f'{c:>14s}' for c in cells)
            + f' {tot_f:6d} / {tot_n:<7d}')

    say('\n' + f'{"config":8s} {"pooled cases":>13s} {"failures":>9s} '
        f'{"95% upper bound on failure rate":>34s}')
    for cfg in CONFIGS:
        f_, n_ = pooled[cfg]
        b = (f'{rule_of_three(n_):.1f}%  (rule of three, zero failures)'
             if f_ == 0 else f'n/a -- {f_} failure(s) observed')
        say(f'{cfg:8s} {n_:13d} {f_:9d} {b:>34s}')

    # ---- repeatability, within a shared case list ----
    say('\n' + '-' * 76)
    say('REPEATABILITY  (only runs sharing a case list)')
    say('-' * 76)
    by_sha = collections.defaultdict(list)
    for r in ok:
        by_sha[r.get('case_list_sha', '')].append(r)

    any_shared = False
    for sha, rows in sorted(by_sha.items()):
        rs = sorted({x['run'] for x in rows}, key=lambda x: (len(x), x))
        if len(rs) < 2:
            continue
        any_shared = True
        say(f'\n  case list {sha}  --  runs {", ".join(rs)}')
        flips = []
        for cfg in CONFIGS:
            seen = collections.defaultdict(dict)
            for x in rows:
                if x['config'] == cfg:
                    seen[x['case_id']][x['run']] = (x['verdict'],
                                                    x['reported_faults'])
            for cid, per in sorted(seen.items()):
                if len(per) < 2:
                    continue
                if len(set(per.values())) > 1:
                    flips.append((cfg, cid, per))
        if not flips:
            n_cmp = sum(1 for cfg in CONFIGS for cid in
                        {x['case_id'] for x in rows})
            say(f'    IDENTICAL on every case and every configuration.')
            say(f'    Each staged configuration reproduced its exact fault set.')
        else:
            say(f'    {len(flips)} case/config combinations changed between runs:')
            for cfg, cid, per in flips[:20]:
                say(f'      {cid:7s} {cfg:7s}')
                for rn in sorted(per):
                    v, f_ = per[rn]
                    say(f'          run {rn}: {v:5s}  {f_ or "(no faults)"}')
            if len(flips) > 20:
                say(f'      ... and {len(flips) - 20} more')
            say('\n    A flip is the system giving two different answers to the')
            say('    same staged configuration. Each one needs explaining.')
    if not any_shared:
        say('  no two runs share a case list; nothing to compare case-by-case')

    # ---- per-slot error tally ----
    say('\n' + '-' * 76)
    say('SLOT-LEVEL ERRORS, POOLED OVER EVERY RUN')
    say('-' * 76)
    tally = collections.defaultdict(lambda: collections.Counter())
    seen_case = set()                 # count each staging once, not once per config
    staged_empty = collections.Counter()
    for r in ok:
        states = dict(s.split(':') for s in r['reported_states'].split()
                      if ':' in s)
        miss = set((r['staged_missing'] or '').split())
        inv = set((r['staged_inverted'] or '').split())
        for sid, got in states.items():
            want = ('EMPTY' if sid in miss else
                    'UPSIDE_DOWN' if sid in inv else 'CORRECT')
            if got != want:
                tally[r['config']][sid] += 1
        key = (r['run'], r['case_id'])
        if key not in seen_case:
            seen_case.add(key)
            for sid in miss:
                staged_empty[sid] += 1

    bad_slots = sorted({s for c in tally for s in tally[c]})
    if not bad_slots:
        say('  no slot-level errors in any run')
    else:
        say(f'{"slot":6s} {"times staged empty":>19s} '
            + ' '.join(f'{c:>8s}' for c in CONFIGS))
        for sid in bad_slots:
            say(f'{sid:6s} {staged_empty[sid]:19d} '
                + ' '.join(f'{tally[c][sid]:8d}' for c in CONFIGS))
        say('\n  A slot that errs repeatedly under one configuration and never')
        say('  under the others is a model-specific blind spot, not noise.')

    # ---- margins ----
    say('\n' + '-' * 76)
    say('CONFIDENCE MARGIN, POOLED  (correctness families only)')
    say('-' * 76)
    say(f'{"config":8s} {"n":>5s} {"min":>9s} {"mean":>9s} {"below 0.9":>10s}')
    for cfg in CONFIGS:
        ms = [float(x['margin_min']) for x in ok
              if x['config'] == cfg and x['margin_min']]
        if ms:
            say(f'{cfg:8s} {len(ms):5d} {min(ms):9.4f} {stats.mean(ms):9.4f} '
                f'{sum(1 for m in ms if m < 0.9):10d}')

    # ---- latency ----
    say('\n' + '-' * 76)
    say('INFERENCE TIME, POOLED  (ms)')
    say('-' * 76)
    say('  Inference only. Camera acquisition and segmentation are not')
    say('  comparable across runs and are excluded.')
    say(f'{"config":8s} {"n":>5s} {"mean":>9s} {"median":>9s} {"p95":>9s}')
    for cfg in CONFIGS:
        v = sorted(float(x['t_infer_ms']) for x in ok
                   if x['config'] == cfg and x.get('t_infer_ms'))
        if v:
            p95 = v[min(len(v) - 1, int(0.95 * len(v)))]
            say(f'{cfg:8s} {len(v):5d} {stats.mean(v):9.1f} '
                f'{stats.median(v):9.1f} {p95:9.1f}')

    pathlib.Path(a.out).write_text('\n'.join(out) + '\n')
    print(f'\nwritten -> {a.out}')


if __name__ == '__main__':
    main()
