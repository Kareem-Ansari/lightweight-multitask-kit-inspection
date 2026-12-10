#!/usr/bin/env python3
"""
Live preview and inspection in resizable windows.

pi_inspect_mt.py calls cv2.imshow() without namedWindow(), so its windows are
WINDOW_AUTOSIZE and the 672x672 result window does not fit a small Pi display.

This runs the same inspector in WINDOW_NORMAL windows. It imports
pi_inspect_mt, so the pipeline, the model and the verdict logic are the same.

    python3 live.py
    python3 live.py --model bayesian_28k_dyn.tflite
    python3 live.py --win 420            smaller windows
    python3 live.py --camera 1

    SPACE   inspect the current frame
    s       save the current result image
    q       quit
"""
import argparse
import os
import sys

import cv2
import pi_inspect_mt as PI

ap = argparse.ArgumentParser()
ap.add_argument('--model',  default='kit_mt_dyn.tflite')
ap.add_argument('--config', default='pi_config.json')
ap.add_argument('--camera', type=int, default=0)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--win', type=int, default=520,
                help='width of each window in pixels (default 520)')
a = ap.parse_args()

for f in (a.model, a.config):
    if not os.path.exists(f):
        sys.exit(f'{f} not found -- run this from ~/inspect')

insp = PI.MultiTaskInspector(a.model, a.config, threads=a.threads)
cap  = PI.open_camera(a.camera)

W = a.win
WINDOWS = [('camera', W, int(W * 9 / 16), 20),
           ('result', W, W,               40 + W)]
for name, w, h, x in WINDOWS:
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, w, h)
    cv2.moveWindow(name, x, 20)

print(f'\nwindows {W}px wide, drag to resize')
print('SPACE inspect | s save | q quit\n')

result_img = None
shots = 0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        prev = frame.copy()
        cv2.putText(prev, 'SPACE inspect   s save   q quit', (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('camera', prev)
        if result_img is not None:
            cv2.imshow('result', result_img)

        k = cv2.waitKey(1) & 0xFF

        if k == ord('q'):
            break

        if k == ord(' '):
            r = insp.run(frame)
            PI.report(r)
            if r['ok']:
                result_img = insp.annotate(r)
                magenta = [s for s, st in r['states'].items()
                           if st == 'UNCERTAIN']
                if magenta:
                    print(f'  UNCERTAIN (heads disagree): {", ".join(magenta)}')
            else:
                result_img = None

        if k == ord('s') and result_img is not None:
            shots += 1
            fn = f'live_{shots:02d}.png'
            cv2.imwrite(fn, result_img)
            print(f'  saved {fn}')
finally:
    cap.release()
    cv2.destroyAllWindows()
