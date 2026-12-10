#!/usr/bin/env python3
"""Live view: camera + normalised view with slot boxes. No model, just geometry."""
import json, sys
import numpy as np, cv2

CFG = json.load(open('pi_config.json'))
SLOTS = CFG['slots']
O_SLOTS = set(CFG['orient_slots'])

def segment(img):
    W = CFG['warp_size']; h, w = img.shape[:2]
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(CFG['hsv_lower'], np.uint8),
                            np.array(CFG['hsv_upper'], np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (CFG['morph_k'],)*2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None, None
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < CFG['min_area']: return None, None
    hull = cv2.convexHull(largest)
    hm = np.zeros((h,w), np.uint8); cv2.fillPoly(hm, [hull], 255)
    masked = img.copy(); masked[hm==0] = 0
    rect = cv2.minAreaRect(largest)
    box = np.intp(cv2.boxPoints(rect)); ctr = np.mean(box, axis=0)
    top = box[box[:,1] < ctr[1]]; bot = box[box[:,1] >= ctr[1]]
    if len(top)!=2 or len(bot)!=2: return None, box
    tl,tr = top[np.argmin(top[:,0])], top[np.argmax(top[:,0])]
    bl,br = bot[np.argmin(bot[:,0])], bot[np.argmax(bot[:,0])]
    M = cv2.getPerspectiveTransform(np.float32([tl,tr,br,bl]),
                                    np.float32([[0,0],[W,0],[W,W],[0,W]]))
    return cv2.warpPerspective(masked, M, (W,W)), box

cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(cam, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened(): sys.exit("cannot open camera")
print("q = quit,  s = save a snapshot")

while True:
    ok, f = cap.read()
    if not ok: continue
    warped, box = segment(f)
    left = cv2.resize(f, (640, int(640*f.shape[0]/f.shape[1])))
    if box is not None:
        cv2.drawContours(left, [(box*640/f.shape[1]).astype(int)], 0, (0,255,255), 2)
    if warped is None:
        cv2.putText(left, "KIT NOT DETECTED", (12,34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
        right = np.full((640,640,3), 30, np.uint8)
    else:
        cv2.putText(left, "KIT DETECTED", (12,34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,220,0), 2)
        vis = warped.copy()
        for s in SLOTS:
            x1,y1,x2,y2 = s['box']
            c = (255,255,0) if s['id'] in O_SLOTS else (0,220,0)
            cv2.rectangle(vis,(x1,y1),(x2,y2),c,2)
            cv2.putText(vis,s['id'],(x1+2,max(y1-4,10)),
                        cv2.FONT_HERSHEY_SIMPLEX,0.34,c,1)
        right = cv2.resize(vis, (640,640), interpolation=cv2.INTER_NEAREST)
    cv2.imshow('camera', left)
    cv2.imshow('normalised view + slot boxes', right)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'): break
    if k == ord('s') and warped is not None:
        cv2.imwrite('snap_raw.jpg', f); cv2.imwrite('snap_warped.jpg', right)
        print("saved snap_raw.jpg and snap_warped.jpg")

cap.release(); cv2.destroyAllWindows()
