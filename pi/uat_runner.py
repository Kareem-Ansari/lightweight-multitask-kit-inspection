#!/usr/bin/env python3
"""
Execute the frozen UAT case list on the Raspberry Pi.

Reads uat_cases.csv (generated once, frozen, hashed), walks it in the
generated execution order, and for every staged kit state runs all four model
configurations live. Writes one CSV row per inspection, archives the frame
each inspection used, and never deletes anything.

    python3 uat_runner.py                  resume at the next unexecuted case
    python3 uat_runner.py --dry-run        rehearsal; writes to a scratch file
    python3 uat_runner.py --session 2      label this sitting session 2
    python3 uat_runner.py --no-control     skip the session control case
    python3 uat_runner.py --only C019      run one named case and stop

The runner owns the verdict logic, including the UNCERTAIN rule, so its
results do not depend on which version of pi_inspect_mt.py is installed.
It borrows only segmentation, slot extraction and the slot map from there.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np

# ---- runtime ----
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter

import cv2

# ---- adapter ----
# The only dependency on pi_inspect_mt.py. If a name differs there, change it here.
import pi_inspect_mt as PI

CFG_PATH = 'pi_config.json'
CFG      = json.load(open(CFG_PATH))

SLOTS          = CFG['slots']
SLOT_IDS       = [s['id'] for s in SLOTS]
SLOT_W, SLOT_H = CFG['slot_size']
ORIENT_SLOTS   = list(CFG.get('orient_slots') or PI.DEFAULT_ORIENT)
ORIENT_CLASSES = list(PI.ORIENT_CLASSES)

SEGMENT = PI.segment_pallet     # (frame, cfg)            -> warped | None
EXTRACT = PI.extract_slots      # (warped, slots, sw, sh) -> [crop] | None

_unknown = [s for s in ORIENT_SLOTS if s not in SLOT_IDS]
if _unknown:
    sys.exit(f'{CFG_PATH} names orientation slots not in the slot list: {_unknown}')

# ---- configuration ----
CONFIGS = [
    ('CFG-1', 'kit_mt_dyn.tflite',       115684),
    ('CFG-2', 'best_dyn.tflite',          57350),
    ('CFG-3', 'bayesian_28k_dyn.tflite',  28815),
    ('CFG-4', 'small_dyn.tflite',         15515),
]

CASES_CSV  = 'uat_cases.csv'
FRAME_DIR  = 'frames'
THRESH     = 0.5
WARMUP_FR  = 5        # USB cameras buffer stale frames; flush before capture

VOID_REASONS = {
    '1': 'kit staged incorrectly (operator error)',
    '2': 'camera obstructed or moved',
    '3': 'software or hardware fault',
    '4': 'external disturbance (bench bumped, lighting changed)',
    '5': 'other',
}

FIELDS = ['case_id', 'stratum', 'config', 'params', 'attempt', 'status',
          'run', 'session', 'run_at', 'operator', 'case_list_sha',
          'staged_missing', 'staged_inverted', 'lighting', 'rotation',
          'frame_path', 'reported_states', 'reported_faults', 'verdict',
          'uncertain_slots', 'slot_errors', 'outcome',
          'margin_min', 'pres_conf', 'ori_conf',
          't_capture_ms', 't_seg_ms', 't_prep_ms', 't_infer_ms', 't_total_ms',
          'void_reason', 'verdict_seen_before_void', 'notes']


# ---- helpers ----
def sha16(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]


def staged_states(row):
    """The 26 true part states implied by one case row."""
    missing  = set(row['missing'].split())
    inverted = set(row['inverted'].split())
    out = {}
    for sid in SLOT_IDS:
        if sid in missing:
            out[sid] = 'EMPTY'
        elif sid in inverted:
            out[sid] = 'UPSIDE_DOWN'
        else:
            out[sid] = 'CORRECT'
    return out


class Camera:
    def __init__(self, index=0):
        self.index = index
        self._open()

    def _open(self):
        """Open on V4L2 explicitly.

        OpenCV's default backend here is GStreamer, which drops the stream during
        a long session:
            gst_sample_get_caps: assertion 'GST_IS_SAMPLE (sample)' failed
            retrieveVideoFrame GStreamer: gst_sample_get_caps() returns NULL
        pi_inspect_mt.open_camera() uses CAP_V4L2 for the same reason.
        """
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            sys.exit(f'camera will not open -- try:  '
                     f'sudo fuser -k /dev/video{self.index}')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def grab(self, tries=3):
        """Flush the buffer, then read a frame.

        On a failed read the camera is released, reopened and the read is retried.
        """
        for n in range(1, tries + 1):
            for _ in range(WARMUP_FR):
                self.cap.read()
            ok, frame = self.cap.read()
            if ok and frame is not None:
                return frame
            print(f'    camera read failed ({n}/{tries}) -- reopening')
            try:
                self.cap.release()
            except Exception:
                pass
            time.sleep(1.0)
            self._open()
        raise RuntimeError('camera read failed %d times -- check the USB cable, '
                           'then void this case and retry' % tries)

    def close(self):
        self.cap.release()


class Model:
    def __init__(self, path):
        self.it = Interpreter(model_path=str(path), num_threads=4)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = {}
        for o in self.it.get_output_details():
            self.out['pres' if int(o['shape'][-1]) == 1 else 'ori'] = o
        self.batch = int(self.inp['shape'][0])

    def run(self, crops):
        x = np.stack(crops).astype('float32') / 255.0
        if x.shape[0] != self.batch:
            raise RuntimeError(f'model wants {self.batch} slots, got {x.shape[0]}')
        if self.inp['dtype'] == np.int8:
            sc, zp = self.inp['quantization']
            x = np.clip(np.round(x / sc + zp), -128, 127).astype(np.int8)
        else:
            x = x.astype(self.inp['dtype'])
        self.it.set_tensor(self.inp['index'], x)
        self.it.invoke()
        vals = {}
        for k, o in self.out.items():
            v = self.it.get_tensor(o['index'])
            if o['dtype'] == np.int8:
                sc, zp = o['quantization']
                v = (v.astype('float32') - zp) * sc
            vals[k] = v
        return vals['pres'].reshape(-1), vals['ori']


def decide(p_pres, p_ori):
    """Verdict logic, including the UNCERTAIN rule of UAT plan section 11."""
    states, conf = {}, {}
    for i, sid in enumerate(SLOT_IDS):
        if sid in ORIENT_SLOTS:
            if p_pres[i] < THRESH:
                states[sid] = 'EMPTY'
                conf[sid] = float(1 - p_pres[i])
            else:
                c = int(np.argmax(p_ori[i]))
                # presence says occupied, orientation says EMPTY: contradiction
                states[sid] = 'UNCERTAIN' if c == 0 else ORIENT_CLASSES[c]
                conf[sid] = float(np.max(p_ori[i]))
        else:
            occupied = p_pres[i] >= THRESH
            states[sid] = 'CORRECT' if occupied else 'EMPTY'
            conf[sid] = float(p_pres[i] if occupied else 1 - p_pres[i])
    faults = {s: st for s, st in states.items() if st != 'CORRECT'}
    uncertain = sorted(s for s, st in states.items() if st == 'UNCERTAIN')
    verdict = 'GOOD' if not faults else 'BAD'
    return states, conf, faults, uncertain, verdict


def margin_min(p_ori, truth):
    """Smallest probability assigned to the CORRECT answer, over Group 1."""
    ms = []
    for i, sid in enumerate(SLOT_IDS):
        if sid not in ORIENT_SLOTS:
            continue
        want = truth[sid]
        if want in ORIENT_CLASSES:
            ms.append(float(p_ori[i][ORIENT_CLASSES.index(want)]))
    return min(ms) if ms else float('nan')


def classify(reported, truth):
    """PASS / FAIL -- WRONG / UNCERTAIN, plus the slot error count."""
    errs = sum(1 for sid in SLOT_IDS if reported[sid] != truth[sid])
    if any(v == 'UNCERTAIN' for v in reported.values()):
        return 'UNCERTAIN', errs
    return ('PASS' if errs == 0 else 'FAIL - WRONG'), errs


# ---- one inspection ----
def inspect(cam, model, frame_path):
    # Camera acquisition is timed separately. grab() reads five buffered frames to
    # avoid a stale image (about 200 ms), which is not part of the pipeline time.
    tc = time.perf_counter()
    frame = cam.grab()
    t0 = time.perf_counter()
    warped = SEGMENT(frame, CFG)
    t1 = time.perf_counter()
    if warped is None:
        cv2.imwrite(str(frame_path), frame)
        return None
    crops = EXTRACT(warped, SLOTS, SLOT_W, SLOT_H)
    t2 = time.perf_counter()
    if crops is None:                      # a slot box fell outside the warp
        cv2.imwrite(str(frame_path), frame)
        return None
    p_pres, p_ori = model.run(crops)
    t3 = time.perf_counter()
    cv2.imwrite(str(frame_path), frame)
    return dict(p_pres=p_pres, p_ori=p_ori,
                t_capture=(t0 - tc) * 1e3,
                t_seg=(t1 - t0) * 1e3, t_prep=(t2 - t1) * 1e3,
                t_infer=(t3 - t2) * 1e3, t_total=(t3 - t0) * 1e3)


# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', type=int, default=1)
    ap.add_argument('--operator', default='author')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-control', action='store_true')
    ap.add_argument('--only', default=None, help='run one case id and stop')
    ap.add_argument('--cases', default=CASES_CSV)
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--run', type=int, default=1,
                    help='which repeat of the whole protocol this is; each run '
                         'gets its own results file and frame folder')
    ap.add_argument('--skip-strata', default='',
                    help='comma-separated strata to skip and record as SKIPPED, '
                         'e.g. U. The case list itself is never modified.')
    args = ap.parse_args()

    skip = {s.strip().upper() for s in args.skip_strata.split(',') if s.strip()}

    if args.dry_run:
        results_csv = 'uat_results_dryrun.csv'
        frame_dir = pathlib.Path(FRAME_DIR + '_dryrun')
    elif args.run == 1:
        results_csv = 'uat_results.csv'
        frame_dir = pathlib.Path(FRAME_DIR)
    else:
        results_csv = f'uat_results_run{args.run}.csv'
        frame_dir = pathlib.Path(f'{FRAME_DIR}_run{args.run}')
    frame_dir.mkdir(exist_ok=True)

    cases = list(csv.DictReader(open(args.cases)))
    case_sha = sha16(args.cases)
    by_id = {c['case_id']: c for c in cases}
    cases.sort(key=lambda c: int(c['order']))

    done = set()
    if pathlib.Path(results_csv).exists():
        for r in csv.DictReader(open(results_csv)):
            if r.get('status') == 'OK':
                done.add(r['case_id'])
            if r.get('case_list_sha') and r['case_list_sha'] != case_sha:
                sys.exit(f'!! uat_cases.csv has changed since testing began.\n'
                         f'   results say {r["case_list_sha"]}, file is {case_sha}\n'
                         f'   The case list is frozen. Do not edit it.')

    print('=' * 68)
    print(f'UAT RUNNER{"  [DRY RUN]" if args.dry_run else ""}')
    print(f'  case list   {args.cases}   sha {case_sha}')
    print(f'  cases       {len(cases)} total, {len(done)} already accepted')
    print(f'  run         {args.run}   session {args.session}   '
          f'operator {args.operator}')
    if skip:
        n_skip = sum(1 for c in cases if c['stratum'].upper() in skip)
        print(f'  skipping    strata {", ".join(sorted(skip))}  '
              f'({n_skip} cases, recorded as SKIPPED)')
    print(f'  results     {results_csv}')
    print(f'  frames      {frame_dir}/')
    print('=' * 68)

    print('\nloading models...')
    models = []
    for name, path, params in CONFIGS:
        if not pathlib.Path(path).exists():
            sys.exit(f'!! {path} not found. Copy all four models first.')
        models.append((name, params, Model(path), path))
        print(f'  {name}  {path:28s} {params:>8,} params  batch {models[-1][2].batch}')

    cam = Camera(args.camera)
    new_file = not pathlib.Path(results_csv).exists()
    fh = open(results_csv, 'a', newline='')
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        wr.writeheader(); fh.flush()

    def record(case, cfg, params, attempt, status, res, truth,
               frame_path, void_reason='', seen='', notes=''):
        base = dict(case_id=case['case_id'], stratum=case['stratum'],
                    config=cfg, params=params, attempt=attempt, status=status,
                    run=args.run, session=args.session,
                    run_at=datetime.datetime.now().isoformat(timespec='seconds'),
                    operator=args.operator, case_list_sha=case_sha,
                    staged_missing=case['missing'], staged_inverted=case['inverted'],
                    lighting=case['lighting'], rotation=case.get('condition', ''),
                    frame_path=str(frame_path), void_reason=void_reason,
                    verdict_seen_before_void=seen, notes=notes)
        if res is None:
            base.update(reported_states='', reported_faults='', verdict='NO RESULT',
                        uncertain_slots='', slot_errors='', outcome='FAIL - NO RESULT',
                        margin_min='', pres_conf='', ori_conf='',
                        t_capture_ms='', t_seg_ms='', t_prep_ms='',
                        t_infer_ms='', t_total_ms='')
        else:
            st, conf, faults, unc, verdict = res['decided']
            outcome, errs = classify(st, truth)
            base.update(
                reported_states=' '.join(f'{s}:{st[s]}' for s in SLOT_IDS),
                reported_faults=' '.join(f'{s}:{v}' for s, v in sorted(faults.items())),
                verdict=verdict, uncertain_slots=' '.join(unc), slot_errors=errs,
                outcome=outcome,
                margin_min=f'{margin_min(res["p_ori"], truth):.6f}',
                pres_conf=' '.join(f'{conf[s]:.4f}' for s in SLOT_IDS),
                ori_conf=' '.join(
                    ','.join(f'{x:.4f}' for x in res['p_ori'][SLOT_IDS.index(s)])
                    for s in ORIENT_SLOTS),
                t_capture_ms=f'{res["t_capture"]:.2f}',
                t_seg_ms=f'{res["t_seg"]:.2f}', t_prep_ms=f'{res["t_prep"]:.2f}',
                t_infer_ms=f'{res["t_infer"]:.2f}', t_total_ms=f'{res["t_total"]:.2f}')
        wr.writerow(base); fh.flush()

    def run_case(case, attempt_start=1):
        truth = staged_states(case)
        miss = case['missing'] or '-'
        inv  = case['inverted'] or '-'
        attempt = attempt_start
        while True:
            print('\n' + '-' * 68)
            print(f'  CASE {case["case_id"]}   stratum {case["stratum"]}'
                  f'   order {case["order"]}   attempt {attempt}')
            print(f'  REMOVE   {miss}')
            print(f'  INVERT   {inv}')
            if case.get('condition'):
                print(f'  SCENE    {case["condition"]}')
            print(f'  LIGHTING {case["lighting"]}')
            print('-' * 68)
            input('  stage the kit, verify by eye, then press ENTER to inspect... ')

            results = []
            for name, params, model, path in models:
                fp = frame_dir / f'{case["case_id"]}_{name}_a{attempt}.png'
                try:
                    r = inspect(cam, model, fp)
                except Exception as e:
                    print(f'  {name}: ERROR {type(e).__name__}: {e}')
                    r = None
                if r is not None:
                    r['decided'] = decide(r['p_pres'], r['p_ori'])
                results.append((name, params, r, fp))

            print()
            print(f'  {"config":7s} {"verdict":10s} {"outcome":14s} {"errs":>4s} '
                  f'{"margin":>8s} {"ms":>7s}  faults')
            for name, params, r, fp in results:
                if r is None:
                    print(f'  {name:7s} {"NO RESULT":10s} {"FAIL - NONE":14s}')
                    continue
                st, conf, faults, unc, verdict = r['decided']
                outcome, errs = classify(st, truth)
                f_txt = ', '.join(f'{s}:{v}' for s, v in sorted(faults.items()))[:38] or '-'
                print(f'  {name:7s} {verdict:10s} {outcome:14s} {errs:4d} '
                      f'{margin_min(r["p_ori"], truth):8.4f} {r["t_total"]:7.1f}  {f_txt}')

            print()
            choice = input('  [A]ccept   [V]oid and redo   [S]kip   [Q]uit : ').strip().lower()

            if choice.startswith('v'):
                print('   why:')
                for k, v in VOID_REASONS.items():
                    print(f'     {k}  {v}')
                rk = input('   reason 1-5: ').strip()
                reason = VOID_REASONS.get(rk, 'unspecified')
                if rk == '5':
                    reason = input('   describe: ').strip() or 'other, unspecified'
                seen = input('   had you already seen the verdicts above? [y/n]: ').strip().lower()
                seen = 'yes' if seen.startswith('y') else 'no'
                for name, params, r, fp in results:
                    record(case, name, params, attempt, 'VOIDED', r, truth, fp,
                           void_reason=reason, seen=seen)
                print(f'   voided, logged, nothing deleted. redoing {case["case_id"]}.')
                attempt += 1
                continue

            if choice.startswith('s'):
                note = input('   why skipped: ').strip()
                for name, params, r, fp in results:
                    record(case, name, params, attempt, 'SKIPPED', r, truth, fp, notes=note)
                return 'skip'

            if choice.startswith('q'):
                for name, params, r, fp in results:
                    record(case, name, params, attempt, 'VOIDED', r, truth, fp,
                           void_reason='session ended before accepting', seen='yes')
                return 'quit'

            for name, params, r, fp in results:
                record(case, name, params, attempt, 'OK', r, truth, fp)
            return 'ok'

    # ---- session control case ----
    if not args.no_control and not args.only:
        ctrl = by_id.get('C001')
        if ctrl:
            print('\n### SESSION CONTROL CASE ###')
            print('    Nominal kit. If this fails, stop: conditions have changed.')
            c = dict(ctrl); c['case_id'] = 'CONTROL'
            if run_case(c) == 'quit':
                cam.close(); fh.close(); return

    # ---- the case list ----
    todo = [c for c in cases if c['case_id'] not in done]
    if args.only:
        todo = [c for c in cases if c['case_id'] == args.only]
        if not todo:
            sys.exit(f'no case {args.only}')

    for n, case in enumerate(todo, 1):
        # A skipped stratum is recorded, not dropped, so the case list stays frozen.
        if case['stratum'].upper() in skip:
            truth = staged_states(case)
            for name, path, params in CONFIGS:
                record(case, name, params, 1, 'SKIPPED', None, truth, '',
                       notes=f'stratum {case["stratum"]} excluded by '
                             f'--skip-strata; case list unchanged')
            print(f'\n  {case["case_id"]}  stratum {case["stratum"]}  '
                  f'-- skipped, logged')
            continue

        print(f'\n\n########  {n} of {len(todo)} remaining  ########')
        what = run_case(case)
        if what == 'quit':
            print('\nstopped. re-run to resume at this case.')
            break
    else:
        print('\n\nALL CASES COMPLETE.')

    cam.close(); fh.close()
    print(f'\nresults  -> {results_csv}')
    print(f'frames   -> {frame_dir}/')


if __name__ == '__main__':
    main()
