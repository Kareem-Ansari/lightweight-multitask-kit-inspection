#!/usr/bin/env python3
"""
Re-run saved UAT frames through any model.

Every frame captured during acceptance testing was kept. This replays them
through another model and scores the result against the same staged ground
truth, so models are compared on identical pixels.

It uses pi_inspect_mt.MultiTaskInspector, so preprocessing, input quantization
and output dequantization match the deployed system.

    python3 replay.py --model kit_mt_f32.tflite --tag f32 --only-frames-from CFG-1
    python3 replay.py --model pcqat_11k.tflite  --tag pcqat

Writes replay_<tag>.csv.
"""
import argparse
import csv
import glob
import os
import pathlib
import sys
import time

import cv2
import numpy as np
import pi_inspect_mt as PI

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--config', default='pi_config.json')
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--only-frames-from', default=None,
                help='replay only frames captured by this config, e.g. CFG-1')
ap.add_argument('--results', nargs='*', default=None)
a = ap.parse_args()

# ---- staged truth ----
res_files = a.results or [f for f in ('uat_results.csv', 'uat_results_run2.csv',
                                      'uat_results_run3.csv') if os.path.exists(f)]
if not res_files:
    sys.exit('no results CSVs found; pass them with --results')

truth, runof = {}, {}
for f in res_files:
    for r in csv.DictReader(open(f)):
        if r['status'] != 'OK' or r['case_id'] == 'CONTROL':
            continue
        d = os.path.dirname(r['frame_path']) or 'frames'
        run = r.get('run') or ('1' if d == 'frames' else d.split('_run')[-1])
        runof[d] = run
        truth[(run, r['case_id'])] = (set((r['staged_missing'] or '').split()),
                                      set((r['staged_inverted'] or '').split()),
                                      r['stratum'])
print(f'{len(truth)} staged cases from {len(res_files)} result files')

# ---- run the inspector ----
insp = PI.MultiTaskInspector(a.model, a.config, threads=a.threads)
SLOT_IDS = list(insp.ids)

frames = []
for d in sorted(runof):
    for p in sorted(glob.glob(os.path.join(d, '*.png'))):
        parts = pathlib.Path(p).stem.split('_')
        if len(parts) < 3:
            continue
        case, cfg = parts[0], parts[1]
        if a.only_frames_from and cfg != a.only_frames_from:
            continue
        if (runof[d], case) in truth:
            frames.append((p, runof[d], case, cfg))

print(f'{len(frames)} frames to replay')
if not frames:
    sys.exit('no frames matched')

FIELDS = ['run', 'case_id', 'stratum', 'config', 'origin_config', 'frame_path',
          'reported_states', 'reported_faults', 'verdict', 'slot_errors',
          'outcome', 'p16_state', 'p16_p_present', 'pres_conf', 'status']
out_path = f'replay_{a.tag}.csv'
fh = open(out_path, 'w', newline='')
wr = csv.DictWriter(fh, fieldnames=FIELDS)
wr.writeheader()

i16 = SLOT_IDS.index('p16') if 'p16' in SLOT_IDS else None
n_ok = n_fail = n_seg = 0
t0 = time.time()

for k, (path, run, case, origin) in enumerate(frames, 1):
    miss, inv, stratum = truth[(run, case)]
    frame = cv2.imread(path)
    if frame is None:
        continue

    r = insp.run(frame)
    base = dict(run=run, case_id=case, stratum=stratum, config=a.tag,
                origin_config=origin, frame_path=path)
    if not r['ok']:
        n_seg += 1
        wr.writerow(dict(base, status='NO_SEGMENT', reported_states='',
                         reported_faults='', verdict='', slot_errors='',
                         outcome='FAIL - NO RESULT', p16_state='',
                         p16_p_present='', pres_conf=''))
        fh.flush()
        continue

    states = r['states']
    errs = sum(1 for sid in SLOT_IDS
               if states[sid] != ('EMPTY' if sid in miss else
                                  'UPSIDE_DOWN' if sid in inv else 'CORRECT'))
    faults = ' '.join(f'{s}:{states[s]}' for s in SLOT_IDS
                      if states[s] != 'CORRECT')
    n_ok += errs == 0
    n_fail += errs != 0

    wr.writerow(dict(
        base, status='OK',
        reported_states=' '.join(f'{s}:{states[s]}' for s in SLOT_IDS),
        reported_faults=faults,
        verdict='GOOD' if not faults else 'BAD',
        slot_errors=errs,
        outcome='PASS' if errs == 0 else 'FAIL - WRONG',
        p16_state=states.get('p16', ''),
        p16_p_present=f'{r["probs"][i16]:.6f}' if i16 is not None else '',
        pres_conf=' '.join(f'{c:.6f}' for c in r['probs'])))
    fh.flush()
    if k % 25 == 0:
        print(f'  {k}/{len(frames)}  pass {n_ok}  fail {n_fail}')

fh.close()
print(f'\n{"=" * 62}')
print(f'model      {a.model}')
print(f'frames     {len(frames)} in {(time.time()-t0)/60:.1f} min')
print(f'pass       {n_ok}')
print(f'fail       {n_fail}')
print(f'no segment {n_seg}')
print(f'written    {out_path}')

if n_fail > n_ok:
    print('\n!! more failures than passes. Before reporting this, check that')
    print('   the model matches the slot configuration and that this is the')
    print('   multi-task model, not an older single-task one.')

# ---- p16 ----
rows = [r for r in csv.DictReader(open(out_path)) if r['status'] == 'OK']
staged = [r for r in rows
          if 'p16' in truth[(r['run'], r['case_id'])][0]]
if staged:
    got = sum(1 for r in staged if r['p16_state'] == 'EMPTY')
    print(f'\np16 was staged EMPTY in {len(staged)} replayed frames; '
          f'this model called it EMPTY {got} of {len(staged)}')
    for r in staged:
        print(f'   run {r["run"]} {r["case_id"]:6s} frame from '
              f'{r["origin_config"]:6s} -> {r["p16_state"]:11s} '
              f'p(present) {r["p16_p_present"]}')
    print('\n   CFG-1 (dynamic range) detected it in 2 of 6.')
    print('   Detected reliably here -> the defect is a quantization artefact.')
    print('   Missed here too       -> the defect is in the trained weights.')
