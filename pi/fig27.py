#!/usr/bin/env python3
"""Figure 27 - annotated inspection output, one passing and one failing kit."""
import glob, sys
import cv2, numpy as np
sys.path.insert(0, '/home/pi/Downloads')
from pi_inspect_mt import MultiTaskInspector

HOME   = '/home/pi'
ROOT   = f'{HOME}/inspect'
CFG    = f'{ROOT}/pi_config.json'
FRAMES = [('pass', f'{ROOT}/frames/C001_CFG-3_a1.png'),
          ('fail', f'{ROOT}/frames/C036_CFG-3_a1.png')]
OUT    = f'{ROOT}/figure27.png'
THRESH = 0.5
K      = 3
BOOST  = 1.6
FAITHFUL = False

hits = glob.glob(f'{HOME}/**/bayesian_28k_dyn.tflite', recursive=True)
if not hits:
    raise SystemExit('bayesian_28k_dyn.tflite not found under ' + HOME)
print('model:', hits[0])
insp = MultiTaskInspector(hits[0], CFG, threads=4)

COL = {'CORRECT': (0, 190, 0), 'EMPTY': (0, 0, 255),
       'UNCERTAIN': (255, 0, 255), 'UPSIDE_DOWN': (0, 140, 255)}

def draw(r):
    vis = cv2.resize(r['warped'], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC)
    for i, s in enumerate(insp.slots):
        x1, y1, x2, y2 = [v * K for v in s['box']]
        sid = s['id']
        c = COL[r['states'][sid]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2 * K)
        if i in insp.oidx:
            cv2.rectangle(vis, (x1 - 3*K, y1 - 3*K), (x2 + 3*K, y2 + 3*K),
                          (255, 255, 0), max(1, K // 2))
        cv2.putText(vis, sid, (x1 + 2*K, max(y1 - 3*K, 12*K)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35 * K * BOOST, c,
                    max(1, K - 1), cv2.LINE_AA)
    band = 22 * K
    col = (0, 170, 0) if r['verdict'] == 'GOOD' else (0, 0, 230)
    vis = cv2.copyMakeBorder(vis, band, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(vis, r['verdict'], (4*K, band - 6*K), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * K, col, max(1, K - 1), cv2.LINE_AA)
    return vis

panels = []
for label, path in FRAMES:
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit('cannot read ' + path)
    r = insp.run(frame, thresh=THRESH)
    if not r.get('ok'):
        raise SystemExit('segmentation failed on ' + path)
    print(f'{label}: {r["verdict"]}   faults={r["faults"]}')
    panels.append(insp.annotate(r) if FAITHFUL else draw(r))

h = max(p.shape[0] for p in panels)
def pad(im):
    d = h - im.shape[0]
    return im if d == 0 else cv2.copyMakeBorder(
        im, d // 2, d - d // 2, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))

gut = np.full((h, 16 * K, 3), 255, np.uint8)
fig = cv2.hconcat([pad(panels[0]), gut, pad(panels[1])])
cv2.imwrite(OUT, fig, [cv2.IMWRITE_PNG_COMPRESSION, 6])
print('wrote', OUT, fig.shape)
