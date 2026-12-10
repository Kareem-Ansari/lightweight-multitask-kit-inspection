#!/usr/bin/env python3
"""
Score the recorded UAT results against the acceptance criteria (UAT Plan v4.0).

    python3 analyse_uat.py
    python3 analyse_uat.py --results uat_results_dryrun.csv --cases uat_cases.csv

Stops if the case list has changed since testing began. Prints the criterion
table, per-family counts, margins, latency, the void log and every non-PASS
outcome.
"""

import argparse
import collections
import csv
import hashlib
import pathlib
import statistics as stats
import sys

CORRECTNESS = {'N', 'M', 'D2', 'D3', 'D5', 'O1', 'O2', 'C', 'RT'}
DEPLOYED    = 'CFG-1'
ALLOWANCE   = 2          # failures permitted for optimised configurations


def sha16(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def rule_of_three(n):
    """95% upper bound on a failure rate after n trials with zero failures."""
    return 3.0 / n * 100 if n else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='uat_results.csv')
    ap.add_argument('--cases', default='uat_cases.csv')
    ap.add_argument('--out', default='uat_report.txt')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.results)))
    if not rows:
        sys.exit('no rows in ' + a.results)

    # ---- integrity guard ----
    want = sha16(a.cases)
    recorded = {r['case_list_sha'] for r in rows if r.get('case_list_sha')}
    if recorded and recorded != {want}:
        sys.exit(f'!! case list hash mismatch.\n'
                 f'   results recorded {recorded}\n'
                 f'   {a.cases} is now {want}\n'
                 f'   The frozen list was altered. Analysis refuses to run.')

    out = []
    def say(s=''):
        print(s); out.append(s)

    ok     = [r for r in rows if r['status'] == 'OK' and r['case_id'] != 'CONTROL']
    voided = [r for r in rows if r['status'] == 'VOIDED']
    skipped= [r for r in rows if r['status'] == 'SKIPPED']
    ctrl   = [r for r in rows if r['case_id'] == 'CONTROL']
    configs = sorted({r['config'] for r in ok})

    say('=' * 76)
    say('UAT RESULTS')
    say('=' * 76)
    say(f'  case list sha   {want}')
    say(f'  accepted rows   {len(ok)}')
    say(f'  voided rows     {len(voided)}')
    say(f'  skipped rows    {len(skipped)}')
    say(f'  control rows    {len(ctrl)}')
    say(f'  configurations  {", ".join(configs)}')
    cases_done = {r["case_id"] for r in ok}
    say(f'  cases accepted  {len(cases_done)}')
    say(f'  sessions        {sorted({r["session"] for r in ok})}')

    # ---- per configuration ----
    say('\n' + '-' * 76)
    say('OUTCOMES BY CONFIGURATION')
    say('-' * 76)
    say(f'{"config":8s} {"cases":>6s} {"PASS":>6s} {"WRONG":>6s} {"NONE":>6s} '
        f'{"UNCERT":>7s} {"slot acc":>10s} {"95% bound":>10s}')
    summary = {}
    for cfg in configs:
        sel = [r for r in ok if r['config'] == cfg and r['stratum'] in CORRECTNESS]
        cnt = collections.Counter(r['outcome'] for r in sel)
        errs = sum(int(r['slot_errors'] or 0) for r in sel)
        slots = len(sel) * 26
        acc = (slots - errs) / slots * 100 if slots else float('nan')
        fails = cnt['FAIL - WRONG'] + cnt['FAIL - NO RESULT']
        summary[cfg] = dict(n=len(sel), fails=fails, acc=acc, cnt=cnt)
        bound = f'{rule_of_three(len(sel)):9.1f}%' if fails == 0 else f'{"--":>10s}'
        say(f'{cfg:8s} {len(sel):6d} {cnt["PASS"]:6d} {cnt["FAIL - WRONG"]:6d} '
            f'{cnt["FAIL - NO RESULT"]:6d} {cnt["UNCERTAIN"]:7d} {acc:9.4f}% {bound}')
    say('\n  "95% bound" is the rule-of-three upper bound on the per-case failure')
    say('  rate given zero observed failures. It is blank where a failure occurred.')

    # ---- criteria ----
    say('\n' + '-' * 76)
    say('ACCEPTANCE CRITERIA')
    say('-' * 76)

    def verdict(passed, detail):
        return f'{"PASS" if passed else "FAIL":5s}  {detail}'

    d = summary.get(DEPLOYED)
    if d:
        detail = '{} failures in {} cases'.format(d['fails'], d['n'])
        say(f'A1/A2  {DEPLOYED} zero failures in the correctness families')
        say('       ' + verdict(d['fails'] == 0, detail))
    for cfg in configs:
        if cfg == DEPLOYED:
            continue
        s_ = summary[cfg]
        detail = '{} failures in {} cases'.format(s_['fails'], s_['n'])
        say(f'A3     {cfg} at most {ALLOWANCE} failures')
        say('       ' + verdict(s_['fails'] <= ALLOWANCE, detail))

    no_result = [r for r in ok if r['outcome'] == 'FAIL - NO RESULT']
    say('A5     no FAIL - NO RESULT on any correctness case')
    say('       ' + verdict(not no_result, '{} occurrences'.format(len(no_result))))

    # A7 is withdrawn.
    # Family U stages a partially seated part or a foreign object, but the system
    # only judges present, not present and orientation, so the truth table has no
    # "ambiguous" value and a U case is recorded as all-correct. A7 then contradicts
    # the outcome scoring: GOOD scores PASS but fails A7, and BAD satisfies A7 but
    # scores FAIL - WRONG. U is excluded from every score below and reported only
    # as an observation.
    #
    u_rows = [r for r in ok if r['stratum'] == 'U']
    say('A7     WITHDRAWN -- family U is outside the specified scope')
    say(f'       {len(u_rows)} rows excluded from scoring; see the U section')

    # A9 disagreement -- correctness families only, for the same reason
    dis = []
    for cid in sorted({r['case_id'] for r in ok if r['stratum'] in CORRECTNESS}):
        g = [r for r in ok if r['case_id'] == cid]
        verdicts = {r['config']: r['verdict'] for r in g}
        faultsets = {r['config']: r['reported_faults'] for r in g}
        if len(set(verdicts.values())) > 1 or len(set(faultsets.values())) > 1:
            dis.append((cid, verdicts, faultsets))
    say('A9     configurations agree on verdict AND reported fault set')
    say('       ' + verdict(not dis, '{} cases where configurations differ'.format(len(dis))))
    for cid, v, f in dis[:12]:
        say(f'         {cid}: ' + '  '.join(
            '{}={}'.format(c, v[c]) for c in sorted(v)))
        for c in sorted(f):
            if f[c] != f[sorted(f)[0]]:
                say(f'            {c} reported {f[c] or "(none)"}')
    if len(dis) > 12:
        say(f'         ... and {len(dis)-12} more; see the report file')

    # ---- per family ----
    say('\n' + '-' * 76)
    say('BY FAMILY  (failures / cases)')
    say('-' * 76)
    fams = sorted({r['stratum'] for r in ok})
    say(f'{"family":8s} ' + ' '.join(f'{c:>12s}' for c in configs))
    for f in fams:
        cells = []
        for cfg in configs:
            sel = [r for r in ok if r['config'] == cfg and r['stratum'] == f]
            bad = sum(1 for r in sel if r['outcome'].startswith('FAIL'))
            cells.append(f'{bad:>5d} / {len(sel):<4d}')
        say(f'{f:8s} ' + ' '.join(f'{c:>12s}' for c in cells))

    # ---- margins ----
    say('\n' + '-' * 76)
    say('CONFIDENCE MARGIN  (probability assigned to the correct answer, Group 1)')
    say('-' * 76)
    say('  Correctness families only. An ambiguous staging has no correct')
    say('  answer, so its margin means nothing -- and in run 1 three such')
    say('  cases dominated this entire table.')
    say(f'{"config":8s} {"n":>6s} {"min":>10s} {"mean":>10s} {"below 0.9":>11s}')
    for cfg in configs:
        ms = [float(r['margin_min']) for r in ok
              if r['config'] == cfg and r['stratum'] in CORRECTNESS
              and r['margin_min'] not in ('', None)]
        if not ms:
            continue
        low = sum(1 for m in ms if m < 0.9)
        say(f'{cfg:8s} {len(ms):6d} {min(ms):10.4f} {stats.mean(ms):10.4f} {low:11d}')
    say('\n  The minimum margin is the most informative robustness statistic here:')
    say('  configurations can be identical on accuracy and far apart on margin.')

    if u_rows:
        say('\n' + '-' * 76)
        say('FAMILY U  (excluded from scoring -- observation only)')
        say('-' * 76)
        for r in sorted(u_rows, key=lambda x: (x['case_id'], x['config'])):
            say(f'  {r["case_id"]:7s} {r["config"]:7s} verdict {r["verdict"]:5s}  '
                f'margin {r["margin_min"]}  faults {r["reported_faults"] or "-"}')

    # ---- latency ----
    say('\n' + '-' * 76)
    say('LATENCY  (ms, live inspections)')
    say('-' * 76)
    say(f'{"config":8s} ' + ' '.join(f'{k:>12s}' for k in
        ('t_seg', 't_prep', 't_infer', 't_total', 'per second')))
    for cfg in configs:
        sel = [r for r in ok if r['config'] == cfg and r['t_total_ms']]
        if not sel:
            continue
        cols = []
        for k in ('t_seg_ms', 't_prep_ms', 't_infer_ms', 't_total_ms'):
            v = [float(r[k]) for r in sel]
            cols.append(f'{stats.mean(v):12.1f}')
        tot = stats.mean([float(r['t_total_ms']) for r in sel])
        cols.append(f'{1000/tot:12.1f}')
        say(f'{cfg:8s} ' + ' '.join(cols))

    # ---- voids ----
    say('\n' + '-' * 76)
    say('VOIDED ATTEMPTS')
    say('-' * 76)
    if not voided:
        say('  none')
    else:
        seen = collections.Counter()
        for cid in sorted({r['case_id'] for r in voided}):
            g = [r for r in voided if r['case_id'] == cid]
            r0 = g[0]
            seen[r0['verdict_seen_before_void']] += 1
            say(f'  {cid:8s} attempt {r0["attempt"]}  '
                f'verdict seen: {r0["verdict_seen_before_void"]:3s}  {r0["void_reason"]}')
        say(f'\n  voided before seeing the verdict: {seen.get("no", 0)}')
        say(f'  voided after  seeing the verdict: {seen.get("yes", 0)}')
        if seen.get('yes', 0):
            say('  Voids made after the verdict was visible must each be justified')
            say('  individually in the report.')

    # ---- every non-PASS ----
    say('\n' + '-' * 76)
    say('EVERY NON-PASS OUTCOME')
    say('-' * 76)
    bad = [r for r in ok if r['outcome'] != 'PASS']
    if not bad:
        say('  none')
    for r in bad:
        say(f'  {r["case_id"]:8s} {r["config"]:7s} {r["stratum"]:3s} '
            f'{r["outcome"]:14s} errs {str(r["slot_errors"]):>2s}  '
            f'margin {r["margin_min"]}')
        say(f'           staged  missing[{r["staged_missing"] or "-"}] '
            f'inverted[{r["staged_inverted"] or "-"}]')
        say(f'           report  {r["reported_faults"] or "(none)"}')
        say(f'           frame   {r["frame_path"]}')

    pathlib.Path(a.out).write_text('\n'.join(out) + '\n')
    print(f'\nwritten -> {a.out}')


if __name__ == '__main__':
    main()
