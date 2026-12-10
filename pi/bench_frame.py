#!/usr/bin/env python3
"""
Time a model on a saved frame. No camera needed.

CFG-2 has half the baseline's parameters and 55% of its multiply-accumulates
but runs 70% slower. Two possible causes:

  (a) depthwise separable convolutions are memory-bandwidth bound on this CPU,
      so arithmetic volume does not predict time; or
  (b) XNNPACK's dynamic-range kernels do not cover the depthwise operators, so
      CFG-2 falls back to slower reference kernels.

Timing the same architecture in float32 and int8 separates the two: if those
are fast, the cause is dynamic-range quantization, not separable convolutions.

    python3 bench_frame.py --models kit_mt_dyn.tflite best_dyn.tflite \\
                                    bayesian_28k_dyn.tflite small_dyn.tflite \\
                           --frame frames/C001_CFG-1_a1.png --runs 50
"""
import argparse
import glob
import statistics as st
import sys
import time

import cv2
import numpy as np
import pi_inspect_mt as PI

ap = argparse.ArgumentParser()
ap.add_argument('--models', nargs='+', required=True)
ap.add_argument('--frame', default=None, help='defaults to the first saved frame')
ap.add_argument('--config', default='pi_config.json')
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--runs', type=int, default=50)
ap.add_argument('--warmup', type=int, default=5)
a = ap.parse_args()

frame_path = a.frame
if frame_path is None:
    cands = sorted(glob.glob('frames/*.png') + glob.glob('frames_run2/*.png'))
    if not cands:
        sys.exit('no saved frames found; pass --frame')
    frame_path = cands[0]

frame = cv2.imread(frame_path)
if frame is None:
    sys.exit(f'could not read {frame_path}')
print(f'frame   {frame_path}  {frame.shape[1]}x{frame.shape[0]}')
print(f'runs    {a.runs} (plus {a.warmup} warm-up)\n')

print(f'{"model":28s} {"input dtype":>12s} {"mean ms":>9s} {"median":>9s} {"p95":>9s}')
rows = []
for m in a.models:
    try:
        insp = PI.MultiTaskInspector(m, a.config, threads=a.threads)
    except SystemExit as e:
        print(f'{m:28s}  SKIPPED: {e}')
        continue
    except Exception as e:
        print(f'{m:28s}  FAILED: {type(e).__name__}: {e}')
        continue

    dt = str(np.dtype(insp.inp['dtype']))
    for _ in range(a.warmup):
        insp.run(frame)
    ts = []
    for _ in range(a.runs):
        r = insp.run(frame)
        if not r['ok']:
            break
        ts.append(r['t_inf'])
    if not ts:
        print(f'{m:28s}  segmentation failed on this frame')
        continue
    ts.sort()
    p95 = ts[min(len(ts) - 1, int(0.95 * len(ts)))]
    rows.append((m, st.mean(ts)))
    print(f'{m:28s} {dt:>12s} {st.mean(ts):9.1f} {st.median(ts):9.1f} {p95:9.1f}')
    del insp

if len(rows) > 1:
    base = rows[0][1]
    print(f'\nrelative to {rows[0][0]}:')
    for m, t in rows:
        print(f'  {m:28s} {t/base:5.2f}x')
print('\nInference time only. Segmentation and slot preparation are identical')
print('across models and are excluded.')
