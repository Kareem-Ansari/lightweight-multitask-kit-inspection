#!/usr/bin/env python3
"""
Check camera framing and slot-box alignment without a display.

    python3 align_check.py
    python3 align_check.py --camera 1

Writes three images:

    align_raw.png      the camera frame
    align_warped.png   the rectified top-down view
    align_boxes.png    the warped view with every slot box and id drawn on it

If the boxes in align_boxes.png do not sit over the slots, fix the geometry
before running any inspection.
"""
import argparse
import json
import sys

import cv2
import pi_inspect_mt as PI

ap = argparse.ArgumentParser()
ap.add_argument('--camera', type=int, default=0)
ap.add_argument('--config', default='pi_config.json')
a = ap.parse_args()

cfg    = json.load(open(a.config))
slots  = cfg['slots']
orient = set(cfg.get('orient_slots') or PI.DEFAULT_ORIENT)

# ---- capture ----
cap = cv2.VideoCapture(a.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    sys.exit(f'/dev/video{a.camera} will not open.  '
             f'Try:  sudo fuser -k /dev/video{a.camera}')
for _ in range(5):               # USB cameras serve stale buffered frames
    cap.read()
ok, frame = cap.read()
cap.release()
if not ok:
    sys.exit('camera opened but returned no frame')

cv2.imwrite('align_raw.png', frame)
print(f'align_raw.png       {frame.shape[1]}x{frame.shape[0]}')

# ---- segmentation ----
warped = PI.segment_pallet(frame, cfg)
if warped is None:
    print('\n!! SEGMENTATION FAILED - the kit was not found.')
    print('   Open align_raw.png. The usual causes, in order of likelihood:')
    print('     - part of the kit is outside the frame')
    print('     - something else purple is in view and is larger than the kit')
    print('     - lighting moved the hue outside '
          f"{cfg['hsv_lower']} .. {cfg['hsv_upper']}")
    print(f"     - the kit area is under min_area = {cfg['min_area']} "
          '(camera too far away)')
    sys.exit(1)

cv2.imwrite('align_warped.png', warped)
print(f'align_warped.png    {warped.shape[1]}x{warped.shape[0]}')

# ---- slot boxes ----
vis = warped.copy()
clipped = []
for s in slots:
    x1, y1, x2, y2 = s['box']
    col = (255, 255, 0) if s['id'] in orient else (0, 190, 0)
    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
    cv2.putText(vis, s['id'], (x1 + 2, max(y1 - 3, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    if warped[y1:y2, x1:x2].size == 0:
        clipped.append(s['id'])

cv2.imwrite('align_boxes.png', vis)
print(f'align_boxes.png     {len(slots)} boxes, '
      f'{len(orient)} orientation slots drawn in yellow')

if clipped:
    print(f'\n!! these slot boxes fall outside the warp: {clipped}')
    print('   extract_slots() returns None for this frame and every '
          'inspection would fail.')
    sys.exit(1)

print('\nall slot boxes land inside the warp')
print('Now look at align_boxes.png before you run anything else.')
