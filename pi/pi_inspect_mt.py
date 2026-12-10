#!/usr/bin/env python3
"""
Multi-task kit inspection on Raspberry Pi 5 - CPU only, TFLite.

One model, two heads: presence for all 26 slots, orientation for Group 1.
Runs alongside pi_inspect.py (the validated two-model script) rather than
replacing it, so both can be benchmarked on the same hardware.

Files needed in the same folder:
    kit_mt_dyn.tflite    (or kit_mt_f32.tflite)
    pi_config.json       the same config the two-model script uses

Usage:
    python3 pi_inspect_mt.py                      live window, SPACE = inspect, q = quit
    python3 pi_inspect_mt.py --headless           no window, press Enter to inspect
    python3 pi_inspect_mt.py --bench 50           timing benchmark on one captured frame
    python3 pi_inspect_mt.py --model kit_mt_f32.tflite
    python3 pi_inspect_mt.py --camera 1           use /dev/video1
    python3 pi_inspect_mt.py --orient p1,p2,p3    override which slots get orientation

The orientation head was trained only on Group 1 (p1-p6). Its output for any
other slot is not meaningful, so it is read only for the slots in --orient.
"""
import argparse, json, os, sys, time, csv, datetime
import numpy as np
import cv2

ORIENT_CLASSES = ['EMPTY', 'CORRECT', 'UPSIDE_DOWN']
DEFAULT_ORIENT = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6']


# ---- TFLite runtime: try the lightweight options first ----
def load_interpreter(path, threads):
    for mod, name in [('ai_edge_litert.interpreter', 'ai-edge-litert'),
                      ('tflite_runtime.interpreter', 'tflite-runtime')]:
        try:
            Interp = __import__(mod, fromlist=['Interpreter']).Interpreter
            it = Interp(model_path=path, num_threads=threads)
            print(f"runtime: {name}")
            return it
        except ImportError:
            continue
    try:
        import tensorflow as tf
        print("runtime: full tensorflow")
        return tf.lite.Interpreter(model_path=path, num_threads=threads)
    except ImportError:
        sys.exit("No TFLite runtime found. Run:  "
                 "pip3 install --break-system-packages ai-edge-litert")


# ---- pipeline - identical to pi_inspect.py and to the training notebook ----
def segment_pallet(img, cfg):
    W = cfg['warp_size']; h, w = img.shape[:2]
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(cfg['hsv_lower'], np.uint8),
                            np.array(cfg['hsv_upper'], np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg['morph_k'],) * 2)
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
    top = box[box[:, 1] < ctr[1]]; bottom = box[box[:, 1] >= ctr[1]]
    if len(top) != 2 or len(bottom) != 2: return None
    tl, tr = top[np.argmin(top[:, 0])], top[np.argmax(top[:, 0])]
    bl, br = bottom[np.argmin(bottom[:, 0])], bottom[np.argmax(bottom[:, 0])]
    src = np.float32([tl, tr, br, bl])
    dst = np.float32([[0, 0], [W, 0], [W, W], [0, W]])
    return cv2.warpPerspective(masked, cv2.getPerspectiveTransform(src, dst), (W, W))


def fit_letterbox(crop, out_w, out_h):
    h, w = crop.shape[:2]
    scale = min(out_w / w, out_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    canvas = np.zeros((out_h, out_w, 3), np.uint8)
    y0, x0 = (out_h - nh) // 2, (out_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def extract_slots(warped, slots, sw, sh):
    out = []
    for s in slots:
        x1, y1, x2, y2 = s['box']
        crop = warped[y1:y2, x1:x2]
        if crop.size == 0: return None
        out.append(fit_letterbox(crop, sw, sh))
    return out


# ---- inspection ----
class MultiTaskInspector:
    def __init__(self, model_path, cfg_path, threads=4, orient_slots=None):
        self.cfg   = json.load(open(cfg_path))
        self.slots = self.cfg['slots']
        self.ids   = [s['id'] for s in self.slots]
        self.sw, self.sh = self.cfg['slot_size']

        chosen = (orient_slots
                  or self.cfg.get('orient_slots')
                  or DEFAULT_ORIENT)
        unknown = [s for s in chosen if s not in self.ids]
        if unknown:
            sys.exit(f"--orient names slots that are not in the config: {unknown}")
        self.orient = [s for s in chosen if s in self.ids]
        self.oidx   = {self.ids.index(s) for s in self.orient}

        self.it = load_interpreter(model_path, threads)
        self.it.allocate_tensors()
        self.inp  = self.it.get_input_details()[0]
        outs      = self.it.get_output_details()
        if len(outs) != 2:
            sys.exit(f"expected 2 output tensors (presence, orientation), got {len(outs)}. "
                     f"Is this the multi-task model? For the single-output model use pi_inspect.py")
        try:
            self.op = next(o for o in outs if int(o['shape'][-1]) == 1)
            self.oo = next(o for o in outs if int(o['shape'][-1]) == len(ORIENT_CLASSES))
        except StopIteration:
            sys.exit(f"cannot identify the heads by width; output shapes are "
                     f"{[tuple(o['shape']) for o in outs]}, expected one (...,1) and one (...,3)")

        exp = tuple(self.inp['shape'])
        want = (len(self.slots), self.sh, self.sw, 3)
        if exp != want:
            sys.exit(f"model expects input {exp}, config gives {want}")

        print(f"model {os.path.basename(model_path)} | {len(self.slots)} slots | "
              f"warp {self.cfg['warp_size']} | threads {threads}")
        print(f"one invoke() per kit | orientation read for: {', '.join(self.orient)}")

    def _quant_in(self, x):
        if self.inp['dtype'] == np.float32:
            return x.astype(np.float32)
        s, z = self.inp['quantization']
        return np.round(x / s + z).astype(self.inp['dtype'])

    def _dequant(self, d):
        v = self.it.get_tensor(d['index']).astype(np.float32)
        if d['dtype'] != np.float32:
            s, z = d['quantization']
            v = (v - z) * s
        return v

    def run(self, frame, thresh=0.5):
        t0 = time.perf_counter()
        warped = segment_pallet(frame, self.cfg)
        t1 = time.perf_counter()
        if warped is None:
            return {'ok': False, 't_seg': (t1 - t0) * 1e3}
        crops = extract_slots(warped, self.slots, self.sw, self.sh)
        if crops is None:
            return {'ok': False, 't_seg': (t1 - t0) * 1e3}
        x = np.stack(crops).astype(np.float32) / 255.0
        t2 = time.perf_counter()

        self.it.set_tensor(self.inp['index'], self._quant_in(x))
        self.it.invoke()                                  # one pass, both heads
        p_pres = self._dequant(self.op).ravel()
        p_or   = self._dequant(self.oo)
        t3 = time.perf_counter()

        present = (p_pres >= thresh).astype(int)
        or_cls  = p_or.argmax(1)

        states, conf = {}, {}
        for i, sid in enumerate(self.ids):
            if i in self.oidx:
                if present[i] == 0:
                    states[sid], conf[sid] = 'EMPTY', float(1 - p_pres[i])
                else:
                    c = or_cls[i]
                    states[sid] = 'UNCERTAIN' if c == 0 else ORIENT_CLASSES[c]
                    conf[sid]   = float(p_or[i].max())
            else:
                states[sid] = 'CORRECT' if present[i] else 'EMPTY'
                conf[sid]   = float(p_pres[i] if present[i] else 1 - p_pres[i])

        faults  = {s: st for s, st in states.items() if st != 'CORRECT'}
        missing = [s for s, st in states.items() if st == 'EMPTY']
        flipped = [s for s, st in states.items() if st == 'UPSIDE_DOWN']
        unsure  = [(s, conf[s]) for s in self.ids if conf[s] < 0.75]
        return {'ok': True, 'warped': warped, 'crops': crops,
                'probs': p_pres, 'or_probs': p_or,
                'states': states, 'conf': conf, 'faults': faults,
                'missing': missing, 'flipped': flipped, 'unsure': unsure,
                'verdict': 'GOOD' if not faults else 'BAD',
                't_seg': (t1 - t0) * 1e3, 't_prep': (t2 - t1) * 1e3,
                't_inf': (t3 - t2) * 1e3, 't_total': (t3 - t0) * 1e3}

    def annotate(self, r):
        COL = {'CORRECT': (0, 190, 0), 'EMPTY': (0, 0, 255), 'UNCERTAIN': (255, 0, 255),
               'UPSIDE_DOWN': (0, 140, 255)}
        vis = r['warped'].copy()
        for i, s in enumerate(self.slots):
            x1, y1, x2, y2 = s['box']; sid = s['id']
            c = COL[r['states'][sid]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
            if i in self.oidx:                       # yellow = orientation-checked
                cv2.rectangle(vis, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (255, 255, 0), 1)
            cv2.putText(vis, sid, (x1 + 2, max(y1 - 3, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1)
        big = cv2.resize(vis, (vis.shape[1] * 3 // 2, vis.shape[0] * 3 // 2))
        col = (0, 170, 0) if r['verdict'] == 'GOOD' else (0, 0, 230)
        cv2.rectangle(big, (0, 0), (big.shape[1], 34), (255, 255, 255), -1)
        cv2.putText(big, r['verdict'], (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        cv2.putText(big, f"{r['t_total']:.0f} ms", (big.shape[1] - 110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2)
        return big


def report(r, log_writer=None, img_path=''):
    if not r['ok']:
        print(f"  SEGMENTATION FAILED - kit not detected ({r['t_seg']:.0f} ms)")
        return
    print("=" * 60)
    print(f"  VERDICT : {r['verdict']}")
    for sid, st in r['faults'].items():
        print(f"            {sid:4s} -> {st.replace('_', ' ').lower()}"
              f"   conf {r['conf'][sid]:.2f}")
    if r['unsure']:
        print("  UNSURE  : " + ", ".join(f"{s} ({p:.2f})" for s, p in r['unsure']))
    print(f"  TIMING  : seg {r['t_seg']:.1f} | prep {r['t_prep']:.1f} | "
          f"inference {r['t_inf']:.1f} | total {r['t_total']:.1f} ms")
    print("=" * 60)
    if log_writer:
        log_writer.writerow([datetime.datetime.now().isoformat(timespec='seconds'),
                             img_path, r['verdict'],
                             '|'.join(r['missing']), '|'.join(r['flipped']),
                             f"{r['t_seg']:.2f}", f"{r['t_prep']:.2f}",
                             f"{r['t_inf']:.2f}", f"{r['t_total']:.2f}"])


def open_camera(idx, w=1280, h=720):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {idx} - check `ls /dev/video*`")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    for _ in range(5): cap.read()          # let auto-exposure settle
    ok, f = cap.read()
    if not ok: sys.exit("camera opened but returned no frame")
    print(f"camera {idx}: {f.shape[1]}x{f.shape[0]}")
    return cap


def benchmark(insp, cap, n):
    ok, frame = cap.read()
    if not ok: sys.exit("no frame")
    r = insp.run(frame)
    if not r['ok']:
        sys.exit("segmentation failed on benchmark frame - point the camera at the kit")
    for _ in range(3): insp.run(frame)        # warm-up
    seg, prep, inf, tot = [], [], [], []
    for _ in range(n):
        r = insp.run(frame)
        seg.append(r['t_seg']); prep.append(r['t_prep'])
        inf.append(r['t_inf']); tot.append(r['t_total'])
    f = lambda a: (f"mean {np.mean(a):6.1f}  median {np.median(a):6.1f}  "
                   f"p95 {np.percentile(a, 95):6.1f} ms")
    print(f"\nBENCHMARK  ({n} runs, same frame, 1 invoke per run)")
    print(f"  segmentation : {f(seg)}")
    print(f"  slot prep    : {f(prep)}")
    print(f"  inference    : {f(inf)}")
    print(f"  total        : {f(tot)}")
    print(f"  throughput   : {1000/np.mean(tot):.1f} kits/s  "
          f"({60000/np.mean(tot):.0f} kits/min)")
    print(f"  verdict      : {r['verdict']}  "
          f"{ {k: v for k, v in r['faults'].items()} }")
    print("\ncompare against the two-model script on this same hardware:")
    print("  python3 pi_inspect.py --bench", n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model',  default='kit_mt_dyn.tflite')
    ap.add_argument('--config', default='pi_config.json')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--orient', default='',
                    help='comma-separated slot ids that get orientation (default p1-p6)')
    ap.add_argument('--save', default='inspections_mt')
    a = ap.parse_args()

    orient = [s.strip() for s in a.orient.split(',') if s.strip()] or None
    insp = MultiTaskInspector(a.model, a.config, a.threads, orient)
    cap  = open_camera(a.camera)
    if a.bench:
        benchmark(insp, cap, a.bench); cap.release(); return

    os.makedirs(a.save, exist_ok=True)
    logf = open(os.path.join(a.save, 'log.csv'), 'a', newline='')
    log  = csv.writer(logf)
    if logf.tell() == 0:
        log.writerow(['time', 'image', 'verdict', 'missing', 'upside_down',
                      'seg_ms', 'prep_ms', 'inf_ms', 'total_ms'])

    def do_inspect(frame):
        r  = insp.run(frame)
        fn = os.path.join(a.save, datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.jpg')
        cv2.imwrite(fn, frame)
        report(r, log, fn); logf.flush()
        return r

    try:
        if a.headless:
            print("\nheadless - press Enter to inspect, type q + Enter to quit")
            while True:
                if input().strip().lower() == 'q': break
                ok, frame = cap.read()
                if ok: do_inspect(frame)
        else:
            print("\nwindow mode - SPACE = inspect, q = quit")
            result_img = None
            while True:
                ok, frame = cap.read()
                if not ok: continue
                prev = cv2.resize(frame, (640, 360))
                cv2.putText(prev, "SPACE inspect   q quit", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow('camera', prev)
                if result_img is not None: cv2.imshow('result', result_img)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'): break
                if k == ord(' '):
                    r = do_inspect(frame)
                    result_img = insp.annotate(r) if r['ok'] else None
            cv2.destroyAllWindows()
    finally:
        cap.release(); logf.close()
        print(f"log saved -> {os.path.join(a.save, 'log.csv')}")


if __name__ == '__main__':
    main()
