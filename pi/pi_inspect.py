#!/usr/bin/env python3
"""Full-kit inspection on Raspberry Pi 5 - presence on 26 slots + orientation on G1."""
import argparse, json, os, sys, time, csv, datetime
import numpy as np
import cv2
from ai_edge_litert.interpreter import Interpreter


# ---- pipeline (must match the Colab notebook) ----
def segment_pallet(img, cfg):
    W = cfg['warp_size']; h, w = img.shape[:2]
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(cfg['hsv_lower'], np.uint8),
                            np.array(cfg['hsv_upper'], np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg['morph_k'],)*2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    largest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest) < cfg['min_area']: return None
    hull = cv2.convexHull(largest)
    hm = np.zeros((h, w), np.uint8); cv2.fillPoly(hm, [hull], 255)
    masked = img.copy(); masked[hm == 0] = 0
    rect = cv2.minAreaRect(largest)
    box = np.intp(cv2.boxPoints(rect)); ctr = np.mean(box, axis=0)
    top = box[box[:,1] < ctr[1]]; bottom = box[box[:,1] >= ctr[1]]
    if len(top) != 2 or len(bottom) != 2: return None
    tl, tr = top[np.argmin(top[:,0])], top[np.argmax(top[:,0])]
    bl, br = bottom[np.argmin(bottom[:,0])], bottom[np.argmax(bottom[:,0])]
    src = np.float32([tl, tr, br, bl])
    dst = np.float32([[0,0],[W,0],[W,W],[0,W]])
    return cv2.warpPerspective(masked, cv2.getPerspectiveTransform(src, dst), (W, W))


def fit_letterbox(crop, ow, oh):
    h, w = crop.shape[:2]
    s = min(ow/w, oh/h)
    nw, nh = max(1, int(round(w*s))), max(1, int(round(h*s)))
    r = cv2.resize(crop, (nw, nh),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    c = np.zeros((oh, ow, 3), np.uint8)
    y0, x0 = (oh-nh)//2, (ow-nw)//2
    c[y0:y0+nh, x0:x0+nw] = r
    return c


class Inspector:
    def __init__(self, variant, cfg_path, threads):
        self.cfg = json.load(open(cfg_path))
        self.slots = self.cfg['slots']
        self.ids   = [s['id'] for s in self.slots]
        self.sw, self.sh = self.cfg['slot_size']
        self.o_slots   = self.cfg['orient_slots']
        self.o_classes = self.cfg['orient_classes']
        self.o_idx     = [self.ids.index(s) for s in self.o_slots]

        self.main = Interpreter(model_path=f'kit_{variant}.tflite', num_threads=threads)
        self.main.allocate_tensors()
        self.mi = self.main.get_input_details()[0]; self.mo = self.main.get_output_details()[0]

        self.orient = Interpreter(model_path=f'orient_{variant}.tflite', num_threads=threads)
        self.orient.allocate_tensors()
        self.oi = self.orient.get_input_details()[0]; self.oo = self.orient.get_output_details()[0]

        print(f"variant {variant} | {len(self.slots)} slots | orientation on "
              f"{', '.join(self.o_slots)} | threads {threads}")
        exp = (len(self.slots), self.sh, self.sw, 3)
        got = tuple(self.mi['shape'])
        if got != exp: sys.exit(f"main model expects {got}, config gives {exp}")

    def run(self, frame, thresh=0.5):
        t0 = time.perf_counter()
        warped = segment_pallet(frame, self.cfg)
        t1 = time.perf_counter()
        if warped is None:
            return {'ok': False, 't_seg': (t1-t0)*1e3}
        crops = []
        for s in self.slots:
            x1,y1,x2,y2 = s['box']
            c = warped[y1:y2, x1:x2]
            if c.size == 0: return {'ok': False, 't_seg': (t1-t0)*1e3}
            crops.append(fit_letterbox(c, self.sw, self.sh))
        X = np.stack(crops).astype(np.float32)/255.0
        t2 = time.perf_counter()

        self.main.set_tensor(self.mi['index'], X); self.main.invoke()
        p_main = self.main.get_tensor(self.mo['index']).ravel()
        present = (p_main >= thresh).astype(int)
        t3 = time.perf_counter()

        self.orient.set_tensor(self.oi['index'], X[self.o_idx]); self.orient.invoke()
        p_or = self.orient.get_tensor(self.oo['index'])
        o_cls = p_or.argmax(1)
        t4 = time.perf_counter()

        states, conf = {}, {}
        for i, sid in enumerate(self.ids):
            if sid in self.o_slots:
                j = self.o_slots.index(sid)
                if present[i] == 0:
                    states[sid], conf[sid] = 'EMPTY', float(1-p_main[i])
                else:
                    c = o_cls[j]
                    states[sid] = 'CORRECT' if c == 0 else self.o_classes[c]
                    conf[sid]   = float(p_or[j].max())
            else:
                states[sid] = 'CORRECT' if present[i] else 'EMPTY'
                conf[sid]   = float(p_main[i] if present[i] else 1-p_main[i])

        faults = {s: st for s, st in states.items() if st != 'CORRECT'}
        return {'ok': True, 'warped': warped, 'states': states, 'conf': conf,
                'faults': faults, 'verdict': 'GOOD' if not faults else 'BAD',
                't_seg': (t1-t0)*1e3, 't_prep': (t2-t1)*1e3,
                't_main': (t3-t2)*1e3, 't_orient': (t4-t3)*1e3,
                't_total': (t4-t0)*1e3}

    def annotate(self, r):
        col = {'CORRECT': (0,190,0), 'EMPTY': (0,0,255), 'UPSIDE_DOWN': (0,140,255)}
        vis = r['warped'].copy()
        for s in self.slots:
            x1,y1,x2,y2 = s['box']; c = col[r['states'][s['id']]]
            cv2.rectangle(vis,(x1,y1),(x2,y2),c,2)
            if s['id'] in self.o_slots:
                cv2.rectangle(vis,(x1-3,y1-3),(x2+3,y2+3),(255,255,0),1)
            cv2.putText(vis,s['id'],(x1+2,max(y1-4,10)),cv2.FONT_HERSHEY_SIMPLEX,0.35,c,1)
        big = cv2.resize(vis, (vis.shape[1]*3//2, vis.shape[0]*3//2))
        vc = (0,170,0) if r['verdict']=='GOOD' else (0,0,230)
        cv2.rectangle(big,(0,0),(big.shape[1],36),(255,255,255),-1)
        cv2.putText(big, r['verdict'], (8,27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, vc, 2)
        cv2.putText(big, f"{r['t_total']:.0f} ms", (big.shape[1]-120,27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60,60,60), 2)
        return big


def report(r):
    if not r['ok']:
        print(f"  SEGMENTATION FAILED ({r['t_seg']:.0f} ms)"); return
    print("="*60)
    print(f"  VERDICT : {r['verdict']}")
    for sid, st in r['faults'].items():
        print(f"            {sid} -> {st.replace('_',' ').lower()}   conf {r['conf'][sid]:.2f}")
    print(f"  TIMING  : seg {r['t_seg']:6.1f} | prep {r['t_prep']:5.1f} | "
          f"presence {r['t_main']:5.1f} | orient {r['t_orient']:5.1f} | "
          f"total {r['t_total']:6.1f} ms")
    low = [(s, r['conf'][s]) for s in r['conf'] if r['conf'][s] < 0.75]
    if low: print("  UNSURE  : " + ", ".join(f"{s} ({c:.2f})" for s,c in low))
    print("="*60)


def open_camera(idx, w, h):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if not cap.isOpened(): sys.exit(f"cannot open /dev/video{idx}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(10): cap.read()
    ok, f = cap.read()
    if not ok: sys.exit("camera opened but gave no frame")
    print(f"camera /dev/video{idx}: {f.shape[1]}x{f.shape[0]}")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='dyn', choices=['f32','dyn','int8'])
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--benchall', action='store_true')
    a = ap.parse_args()

    cap = open_camera(a.camera, a.width, a.height)

    if a.benchall:
        ok, frame = cap.read()
        for v in ['f32','dyn','int8']:
            if not os.path.exists(f'kit_{v}.tflite'): continue
            ins = Inspector(v, 'pi_config.json', a.threads)
            r = ins.run(frame)
            if not r['ok']: print(f"  {v}: segmentation failed - aim at the kit"); continue
            for _ in range(3): ins.run(frame)
            ts = [ins.run(frame) for _ in range(30)]
            tot = [x['t_total'] for x in ts]; mn = [x['t_main'] for x in ts]
            org = [x['t_orient'] for x in ts]; sg = [x['t_seg'] for x in ts]
            print(f"  {v:5s} seg {np.mean(sg):6.1f} | presence {np.mean(mn):6.1f} | "
                  f"orient {np.mean(org):5.1f} | total {np.mean(tot):6.1f} ms | "
                  f"{60000/np.mean(tot):5.0f} kits/min | verdict {r['verdict']}\n")
        cap.release(); return

    insp = Inspector(a.variant, 'pi_config.json', a.threads)

    if a.bench:
        ok, frame = cap.read()
        r = insp.run(frame)
        if not r['ok']: sys.exit("segmentation failed - point the camera at the kit")
        for _ in range(3): insp.run(frame)
        ts = [insp.run(frame) for _ in range(a.bench)]
        f = lambda k: np.array([t[k] for t in ts])
        for k in ['t_seg','t_prep','t_main','t_orient','t_total']:
            v = f(k)
            print(f"  {k:9s} mean {v.mean():6.1f}  median {np.median(v):6.1f}  p95 {np.percentile(v,95):6.1f} ms")
        print(f"  throughput {60000/f('t_total').mean():.0f} kits/min")
        cap.release(); return

    os.makedirs('captures', exist_ok=True)
    logf = open('captures/log.csv','a', newline=''); log = csv.writer(logf)
    if logf.tell()==0:
        log.writerow(['time','variant','verdict','faults','seg_ms','main_ms','orient_ms','total_ms'])

    def do(frame):
        r = insp.run(frame)
        report(r)
        if r['ok']:
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            cv2.imwrite(f'captures/{stamp}_raw.jpg', frame)
            cv2.imwrite(f'captures/{stamp}_result.jpg', insp.annotate(r))
            log.writerow([stamp, a.variant, r['verdict'],
                          ';'.join(f"{k}:{v}" for k,v in r['faults'].items()),
                          f"{r['t_seg']:.1f}", f"{r['t_main']:.1f}",
                          f"{r['t_orient']:.1f}", f"{r['t_total']:.1f}"])
            logf.flush()
        return r

    try:
        if a.headless:
            print("\nheadless - Enter to inspect, q + Enter to quit")
            while True:
                if input().strip().lower()=='q': break
                ok, frame = cap.read()
                if ok: do(frame)
        else:
            print("\nSPACE = inspect, q = quit")
            res = None
            while True:
                ok, frame = cap.read()
                if not ok: continue
                p = cv2.resize(frame,(640,360))
                cv2.putText(p,"SPACE inspect   q quit",(10,25),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
                cv2.imshow('camera', p)
                if res is not None: cv2.imshow('result', res)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'): break
                if k == ord(' '):
                    r = do(frame); res = insp.annotate(r) if r['ok'] else None
            cv2.destroyAllWindows()
    finally:
        cap.release(); logf.close()
        print("saved -> captures/log.csv")


if __name__ == '__main__':
    main()
