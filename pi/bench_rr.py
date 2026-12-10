#!/usr/bin/env python3
"""
Round-robin latency measurement.

bench_frame.py times each model to completion before the next one, so a
result depends on the model's position in the sequence. On an uncooled Pi 5
the same kit_mt_f32.tflite measured 225.4 ms as the fifth model of five and
153.2 ms as the third of three.

Here every model is timed once per round, rounds are separated by a cooldown,
and the reported value is the median over rounds of each round's median. The
per-round spread shows any remaining drift.

SoC temperature and the throttle flag are logged with the result.

    python3 bench_rr.py --models kit_mt_dyn.tflite kit_mt_f32.tflite \
                                 best_dyn.tflite best_f32.tflite \
                                 bayesian_28k_dyn.tflite small_dyn.tflite \
                        --frame frames/C001_CFG-1_a1.png \
                        --rounds 6 --runs 12 --cool 20
"""
import argparse
import glob
import itertools
import json
import os
import statistics as st
import subprocess
import sys
import time

import cv2
import numpy as np
import pi_inspect_mt as PI

ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', required=True)
ap.add_argument('--frame', default=None)
ap.add_argument('--config', default='pi_config.json')
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--rounds', type=int, default=6, help='timed passes over the model set')
ap.add_argument('--runs', type=int, default=12, help='invocations per model per round')
ap.add_argument('--warmup', type=int, default=3)
ap.add_argument('--cool', type=float, default=20.0, help='idle seconds between rounds')
ap.add_argument('--out', default='bench_rr.json')
a = ap.parse_args()


def soc_temp():
    """SoC temperature in degrees C, or None where unavailable."""
    try:
        with open('/sys/class/thermal/thermal_zone0/temp') as fh:
            return int(fh.read().strip()) / 1000.0
    except Exception:
        return None


def throttled():
    """vcgencmd throttle word; bit 0 = throttling now, bit 2 = capped now,
    bits 16-18 = it happened at some point since boot."""
    try:
        out = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        return out.split('=')[-1]
    except Exception:
        return None


frame_path = a.frame
if frame_path is None:
    cands = sorted(glob.glob('frames/*.png') + glob.glob('frames_run2/*.png'))
    if not cands:
        sys.exit('no saved frames found; pass --frame')
    frame_path = cands[0]

frame = cv2.imread(frame_path)
if frame is None:
    sys.exit(f'could not read {frame_path}')

print(f'frame    {frame_path}  {frame.shape[1]}x{frame.shape[0]}')
print(f'schedule {a.rounds} rounds x {a.runs} runs, {a.cool:.0f}s cooldown between rounds')
print(f'threads  {a.threads}')
t0 = soc_temp()
print(f'start    {t0:.1f} C  throttle={throttled()}' if t0 else
      f'start    throttle={throttled()}')
print()

# ---- load every model up front so loading cost never lands inside a round ----
insp, order = {}, []
for m in a.models:
    if not os.path.exists(m):
        print(f'  skip {m}: not found')
        continue
    try:
        insp[m] = PI.MultiTaskInspector(m, a.config, threads=a.threads)
        order.append(m)
    except SystemExit as e:
        print(f'  skip {m}: {e}')
    except Exception as e:
        print(f'  skip {m}: {type(e).__name__}: {e}')

if not order:
    sys.exit('no models loaded')

for m in order:
    for _ in range(a.warmup):
        insp[m].run(frame)

samples = {m: [] for m in order}      # per round: that round's median
raw = {m: [] for m in order}          # every invocation
temps = []

# Rotating start position: model i leads round i. Over R rounds every model
# spends an equal share of its measurements early and late within a round.
for rnd in range(a.rounds):
    if rnd:
        time.sleep(a.cool)
    t_pre = soc_temp()
    rot = order[rnd % len(order):] + order[:rnd % len(order)]
    line = []
    for m in rot:
        ts = []
        for _ in range(a.runs):
            r = insp[m].run(frame)
            if not r['ok']:
                break
            ts.append(r['t_inf'])
        if not ts:
            line.append(f'{m}=seg-fail')
            continue
        samples[m].append(st.median(ts))
        raw[m].extend(ts)
        line.append(f'{st.median(ts):.1f}')
    t_post = soc_temp()
    temps.append((t_pre, t_post))
    tstr = (f'{t_pre:.0f}->{t_post:.0f}C' if t_pre and t_post else '')
    print(f'round {rnd + 1}  lead {rot[0]:24s} {tstr:>12s}  ' + '  '.join(line))

print()
print(f'{"model":26s} {"median ms":>10s} {"round min":>10s} {"round max":>10s} '
      f'{"spread":>8s} {"n":>5s}')
res = {}
for m in order:
    if not samples[m]:
        continue
    med = st.median(samples[m])
    lo, hi = min(samples[m]), max(samples[m])
    res[m] = dict(median_ms=med, round_min=lo, round_max=hi,
                  spread_pct=(hi - lo) / med * 100, n=len(raw[m]),
                  rounds=samples[m])
    print(f'{m:26s} {med:10.1f} {lo:10.1f} {hi:10.1f} '
          f'{(hi - lo) / med * 100:7.1f}% {len(raw[m]):5d}')

if len(res) > 1:
    ref = order[0]
    print(f'\nrelative to {ref}:')
    for m in res:
        print(f'  {m:26s} {res[m]["median_ms"] / res[ref]["median_ms"]:5.2f}x')

t1 = soc_temp()
print()
if t0 and t1:
    print(f'temperature {t0:.1f} C at start, {t1:.1f} C at end')
peak = max((p for pair in temps for p in pair if p), default=None)
if peak:
    print(f'peak        {peak:.1f} C')
th = throttled()
print(f'throttle    {th}')
if th and th != '0x0':
    v = int(th, 16)
    now = []
    if v & 0x1:
        now.append('under-voltage NOW')
    if v & 0x4:
        now.append('arm frequency capped NOW')
    if v & 0x8:
        now.append('soft temperature limit NOW')
    ever = []
    if v & 0x10000:
        ever.append('under-voltage has occurred')
    if v & 0x40000:
        ever.append('frequency capping has occurred')
    if v & 0x80000:
        ever.append('soft temperature limit has occurred')
    for s in now:
        print(f'  !! {s}')
    for s in ever:
        print(f'  -- {s} (since boot)')
    if now:
        print('  numbers measured while throttling are not comparable; add')
        print('  cooling or raise --cool and measure again.')

worst = max((res[m]['spread_pct'] for m in res), default=0)
print()
if worst > 8:
    print(f'Largest across-round spread is {worst:.1f}%. That is drift, not')
    print('measurement noise. Raise --cool before quoting these figures.')
else:
    print(f'Largest across-round spread is {worst:.1f}%, within measurement')
    print('noise. Position in the sequence is not driving these numbers.')

with open(a.out, 'w') as fh:
    json.dump(dict(frame=frame_path, threads=a.threads, rounds=a.rounds,
                   runs=a.runs, cool=a.cool, temps=temps,
                   throttle=th, results=res), fh, indent=2)
print(f'\nwritten {a.out}')
print('Inference time only; segmentation and slot preparation are identical')
print('across models and excluded.')
