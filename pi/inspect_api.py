#!/usr/bin/env python3
"""
List what pi_inspect_mt.py exposes, so uat_runner.py binds to the right names.

Run on the Pi in ~/inspect/ before the first UAT run. It changes nothing.

    cd ~/inspect && python3 inspect_api.py
"""
import inspect
import json
import pathlib
import sys

print('=' * 64)
print('pi_inspect_mt.py interface')
print('=' * 64)

try:
    import pi_inspect_mt as PI
except SystemExit:
    print('\n!! pi_inspect_mt.py executed its main() on import.')
    print('   Find the argparse block near the bottom and make sure it sits')
    print('   under:   if __name__ == "__main__":')
    print('   Then re-run this script.')
    sys.exit(1)
except Exception as e:
    print(f'\n!! import failed: {type(e).__name__}: {e}')
    sys.exit(1)

print('\nIMPORT OK\n')

names = [n for n in dir(PI) if not n.startswith('_')]

funcs = []
for n in names:
    o = getattr(PI, n)
    if callable(o) and getattr(o, '__module__', '') == 'pi_inspect_mt':
        funcs.append(n)

print('FUNCTIONS DEFINED IN THE MODULE')
for n in sorted(funcs):
    try:
        sig = str(inspect.signature(getattr(PI, n)))
    except Exception:
        sig = '(signature unavailable)'
    print(f'  {n}{sig}')

print('\nMODULE-LEVEL CONSTANTS')
for n in sorted(x for x in names if x.isupper()):
    v = repr(getattr(PI, n))
    print(f'  {n} = {v[:100]}{"..." if len(v) > 100 else ""}')

# ---- the specific names uat_runner.py needs ----
print('\nNAMES THE UAT RUNNER NEEDS')
NEEDED = ['segment_pallet', 'extract_all_slots', 'kit_cfg',
          'SLOT_IDS', 'ORIENT_SLOTS', 'ORIENT_CLASSES',
          'SLOT_H', 'SLOT_W', 'NUM_SLOTS', 'WARP']
for n in NEEDED:
    ok = hasattr(PI, n)
    print(f'  {"OK  " if ok else "MISS"} {n}')

# ---- config file ----
print('\npi_config.json')
p = pathlib.Path('pi_config.json')
if p.exists():
    try:
        cfg = json.loads(p.read_text())
        def shape(v, d=0):
            pad = '    ' + '  ' * d
            if isinstance(v, dict):
                for k2, v2 in list(v.items())[:14]:
                    if isinstance(v2, (dict, list)):
                        print(f'{pad}{k2}: {type(v2).__name__}[{len(v2)}]')
                        if d < 1:
                            shape(v2, d + 1)
                    else:
                        print(f'{pad}{k2}: {repr(v2)[:60]}')
            elif isinstance(v, list) and v:
                print(f'{pad}first item: {repr(v[0])[:80]}')
        shape(cfg)
    except Exception as e:
        print('  could not parse:', e)
else:
    print('  not found in the current directory')

# ---- camera ----
print('\nCAMERA')
try:
    import cv2
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ok, fr = cap.read()
        print(f'  /dev/video0 opens; frame {fr.shape if ok else "READ FAILED"}')
    else:
        print('  /dev/video0 will not open -- try: sudo fuser -k /dev/video0')
    cap.release()
except Exception as e:
    print(f'  {type(e).__name__}: {e}')

# ---- runtime ----
print('\nRUNTIME')
for mod in ('ai_edge_litert.interpreter', 'tflite_runtime.interpreter'):
    try:
        __import__(mod)
        print(f'  OK   {mod}')
    except ImportError:
        print(f'  --   {mod}')

print('\nmodels present in this directory:')
for f in sorted(pathlib.Path('.').glob('*.tflite')):
    print(f'  {f.name:34s} {f.stat().st_size/1024:8.1f} KB')

print('\n' + '=' * 64)
print('Send this whole output back before running uat_runner.py.')
print('=' * 64)
